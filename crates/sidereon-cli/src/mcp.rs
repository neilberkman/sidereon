use std::collections::{HashMap, VecDeque};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sidereon::astro::passes::{GroundStation, PassError, PassPredictionOptions, UtcInstant};
use sidereon::astro::sgp4;
use sidereon::astro::tle::{self, TlePolicy};
use sidereon::{
    decode_crinex, horizontal_radius_at, load_rinex_nav, load_rinex_obs, load_sp3,
    metrics_from_enu_covariance_m2, parse_antex, parse_rinex_nav, parse_rinex_obs, passes,
    solve_spp, spherical_radius_at, spp_inputs_from_rinex_obs, vertical_radius_at,
};
use sidereon_core::astro::angles::rad_to_deg_ref;
use sidereon_core::{smooth_track_rts, TrackCoordinateFrame, TrackFilter, TrackRtsHistoryBuilder};

use crate::qc_log_report;
use crate::solve_rinex_report;
use crate::{detect_format, tle_rejection_lines, DetectedFormat, NavSummary};

/// `serve-mcp --profile` value, checked by the argument parser.
#[derive(Debug, Clone, Copy, PartialEq, clap::ValueEnum)]
pub(crate) enum Profile {
    Gnss,
    Astro,
    All,
}

impl Profile {
    fn allows_node(&self, node: &str) -> bool {
        match self {
            Self::All => true,
            Self::Gnss => {
                matches!(
                    node,
                    "ObservationFile"
                        | "BroadcastEphemeris"
                        | "Sp3"
                        | "Antex"
                        | "SolveInputs"
                        | "ReceiverSolution"
                        | "PositionErrorMetrics"
                        | "TrackFilter"
                        | "TrackRtsHistory"
                        | "TrackPoint"
                        | "Path"
                        | "FusionState"
                        | "RtkBaseline"
                        | "StaticReferenceSolution"
                        | "SsrCorrectionStore"
                )
            }
            Self::Astro => {
                matches!(
                    node,
                    "Path"
                        | "TleSet"
                        | "PredictedPass"
                        | "GroundStation"
                        | "PassPredictionOptions"
                        | "SsrCorrectionStore"
                        | "BroadcastEphemeris"
                )
            }
        }
    }

    fn allows_tool(&self, function_path: &str) -> bool {
        match self {
            Self::All => true,
            Self::Gnss => {
                matches!(
                    function_path,
                    "solve_rinex" | "qc_log" | "error_metrics" | "inspect_file" | "clean_track"
                )
            }
            Self::Astro => matches!(function_path, "predict_passes"),
        }
    }
}

#[derive(Serialize)]
struct RpcResponse {
    jsonrpc: &'static str,
    id: Option<Value>,
    result: Option<Value>,
    error: Option<Value>,
}

#[derive(Serialize)]
struct RpcError {
    code: i64,
    message: String,
}

impl RpcError {
    fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

#[derive(Deserialize)]
struct RpcRequest {
    method: String,
    id: Option<Value>,
    params: Option<Value>,
}

#[derive(Clone)]
struct ToolInvocation {
    name: &'static str,
    function_path: &'static str,
    description: &'static str,
    schema: Value,
    function: fn(Value) -> Result<Value>,
}

#[derive(Clone)]
struct CapabilityEdge {
    from: &'static str,
    to: &'static str,
    function_path: &'static str,
    name: &'static str,
    description: &'static str,
    invokable: bool,
}

struct CapabilityGraph {
    profile: Profile,
    nodes: Vec<&'static str>,
    edges: Vec<CapabilityEdge>,
    tool_invocations: HashMap<&'static str, ToolInvocation>,
}

pub(crate) fn serve_mcp_command(profile: Profile) -> Result<()> {
    let graph = CapabilityGraph::v1(profile);

    let stdin = io::stdin();
    let mut out = io::stdout();

    for line in BufReader::new(stdin.lock()).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let request: RpcRequest = serde_json::from_str(&line).context("parse MCP json")?;
        // JSON-RPC notifications (no id) never receive responses; MCP clients
        // send notifications/initialized right after the handshake.
        if request.id.is_none() {
            continue;
        }
        let response = handle_request(request, &graph);
        let encoded = serde_json::to_string(&response)?;
        out.write_all(encoded.as_bytes())?;
        out.write_all(b"\n")?;
        out.flush()?;
    }

    Ok(())
}

fn handle_request(request: RpcRequest, graph: &CapabilityGraph) -> RpcResponse {
    let params = request.params.unwrap_or_else(|| json!({}));
    match request.method.as_str() {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("2024-11-05");
            RpcResponse {
                jsonrpc: "2.0",
                id: request.id,
                result: Some(json!({
                    "protocolVersion": requested,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {
                        "name": "sidereon",
                        "version": env!("CARGO_PKG_VERSION"),
                        "profile": format!("{:?}", graph.profile),
                    },
                })),
                error: None,
            }
        }
        "ping" => RpcResponse {
            jsonrpc: "2.0",
            id: request.id,
            result: Some(json!("pong")),
            error: None,
        },
        "tools/list" => RpcResponse {
            jsonrpc: "2.0",
            id: request.id,
            result: Some(json!({"tools": graph.tool_list()})),
            error: None,
        },
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match graph.visible_tool_named(name) {
                Some(tool) => match (tool.function)(arguments) {
                    Ok(result) => RpcResponse {
                        jsonrpc: "2.0",
                        id: request.id,
                        result: Some(json!({
                            "content": [{
                                "type": "text",
                                "text": serde_json::to_string_pretty(&result)
                                    .unwrap_or_else(|_| result.to_string()),
                            }],
                            "structuredContent": result,
                            "isError": false,
                        })),
                        error: None,
                    },
                    Err(error) => RpcResponse {
                        jsonrpc: "2.0",
                        id: request.id,
                        result: Some(json!({
                            "content": [{"type": "text", "text": error.to_string()}],
                            "isError": true,
                        })),
                        error: None,
                    },
                },
                None => RpcResponse {
                    jsonrpc: "2.0",
                    id: request.id,
                    result: None,
                    error: Some(json!(RpcError::new(-32601, "tool not found"))),
                },
            }
        }
        "resources/list" => RpcResponse {
            jsonrpc: "2.0",
            id: request.id,
            result: Some(json!({"resources": Layer3Resources::all_list()})),
            error: None,
        },
        "resources/read" => {
            let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
            if let Some(value) = Layer3Resources::read(uri, graph) {
                RpcResponse {
                    jsonrpc: "2.0",
                    id: request.id,
                    result: Some(value),
                    error: None,
                }
            } else {
                RpcResponse {
                    jsonrpc: "2.0",
                    id: request.id,
                    result: None,
                    error: Some(json!(RpcError::new(-32001, "unknown resource"))),
                }
            }
        }
        "capability/map" => RpcResponse {
            jsonrpc: "2.0",
            id: request.id,
            result: Some(graph.capability_map()),
            error: None,
        },
        "capability/operations_on" => {
            let node = params.get("node").and_then(Value::as_str).unwrap_or("");
            RpcResponse {
                jsonrpc: "2.0",
                id: request.id,
                result: Some(json!({"operations": graph.operations_on(node)})),
                error: None,
            }
        }
        "capability/from_format" => {
            let description = params
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            RpcResponse {
                jsonrpc: "2.0",
                id: request.id,
                result: Some(json!({"paths": graph.from_format(description)})),
                error: None,
            }
        }
        "capability/path" => {
            let from = params.get("from").and_then(Value::as_str).unwrap_or("");
            let to = params.get("to").and_then(Value::as_str).unwrap_or("");
            RpcResponse {
                jsonrpc: "2.0",
                id: request.id,
                result: Some(json!({"path": graph.path(from, to)})),
                error: None,
            }
        }
        "capability/describe" => {
            let function_path = params
                .get("function_path")
                .and_then(Value::as_str)
                .unwrap_or("");
            if let Some(schema) = graph.describe(function_path) {
                RpcResponse {
                    jsonrpc: "2.0",
                    id: request.id,
                    result: Some(schema),
                    error: None,
                }
            } else {
                RpcResponse {
                    jsonrpc: "2.0",
                    id: request.id,
                    result: None,
                    error: Some(json!(RpcError::new(-32601, "unknown function path"))),
                }
            }
        }
        "capability/invoke" => {
            let function_path = params
                .get("function_path")
                .and_then(Value::as_str)
                .unwrap_or("");
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match graph.invoke(function_path, arguments) {
                Ok(result) => RpcResponse {
                    jsonrpc: "2.0",
                    id: request.id,
                    result: Some(json!({"status": "ok", "result": result})),
                    error: None,
                },
                Err(error) => RpcResponse {
                    jsonrpc: "2.0",
                    id: request.id,
                    result: Some(json!({
                        "function_path": function_path,
                        "status": "not invokable in v1",
                        "graph_entry": graph.entry_for_path(function_path),
                        "error": error.to_string(),
                    })),
                    error: Some(json!(RpcError::new(-32000, "not invokable in v1"))),
                },
            }
        }
        _ => RpcResponse {
            jsonrpc: "2.0",
            id: request.id,
            result: None,
            error: Some(json!(RpcError::new(-32601, "method not found"))),
        },
    }
}

impl CapabilityGraph {
    fn v1(profile: Profile) -> Self {
        let _load_rinex_obs = |path: &str| load_rinex_obs(path);
        let _load_rinex_nav = |path: &str| load_rinex_nav(path);
        let _load_sp3: fn(&[u8]) -> sidereon::Result<sidereon::ephemeris::Sp3> = load_sp3;
        let _ = parse_rinex_obs;
        let _ = parse_rinex_nav;
        let _ = parse_antex;
        let _ = sgp4::parse_tle_file;
        let _ = spp_inputs_from_rinex_obs::<dyn sidereon::positioning::RinexSppAssemblySource>;
        let _ = solve_spp;
        let _ = sidereon::metrics_from_position_covariance;
        let _ = TrackFilter::from_position3;
        let _ = TrackFilter::predict_recorded;
        let _ = TrackFilter::update_position_recorded;
        let _ = smooth_track_rts;
        let _ = passes::predict_passes;

        let nodes = vec![
            "Path",
            "ObservationFile",
            "BroadcastEphemeris",
            "Sp3",
            "Antex",
            "TleSet",
            "SolveInputs",
            "ReceiverSolution",
            "PositionErrorMetrics",
            "TrackPoint",
            "TrackFilter",
            "TrackRtsHistory",
            "FusionState",
            "RtkBaseline",
            "StaticReferenceSolution",
            "SsrCorrectionStore",
            "GroundStation",
            "PredictedPass",
            "PassPredictionOptions",
        ];

        let edges = vec![
            CapabilityEdge {
                from: "Path",
                to: "ObservationFile",
                function_path: "sidereon::load_rinex_obs",
                name: "load_rinex_obs",
                description: "Load RINEX OBS from path",
                invokable: false,
            },
            CapabilityEdge {
                from: "Path",
                to: "BroadcastEphemeris",
                function_path: "sidereon::load_rinex_nav",
                name: "load_rinex_nav",
                description: "Load RINEX NAV from path",
                invokable: false,
            },
            CapabilityEdge {
                from: "Path",
                to: "Sp3",
                function_path: "sidereon::load_sp3",
                name: "load_sp3",
                description: "Load SP3 precise orbits from bytes",
                invokable: false,
            },
            CapabilityEdge {
                from: "Path",
                to: "Antex",
                function_path: "sidereon::parse_antex",
                name: "parse_antex",
                description: "Parse ANTEX from text",
                invokable: false,
            },
            CapabilityEdge {
                from: "Path",
                to: "TleSet",
                function_path: "sidereon::astro::sgp4::parse_tle_file",
                name: "parse_tle_file",
                description: "Parse TLE file with tolerant name-line handling",
                invokable: false,
            },
            CapabilityEdge {
                from: "ObservationFile",
                to: "SolveInputs",
                function_path: "sidereon::spp_inputs_from_rinex_obs",
                name: "spp_inputs_from_rinex_obs",
                description: "Build SPP epoch inputs from RINEX OBS",
                invokable: false,
            },
            CapabilityEdge {
                from: "BroadcastEphemeris",
                to: "SolveInputs",
                function_path: "sidereon::spp_inputs_from_rinex_obs",
                name: "spp_inputs_from_rinex_obs",
                description: "Build SPP inputs using broadcast context",
                invokable: false,
            },
            CapabilityEdge {
                from: "Sp3",
                to: "SolveInputs",
                function_path: "sidereon::positioning::RinexSppSource::with_broadcast_context",
                name: "with_broadcast_context",
                description: "Build SP3 context for SPP assembly",
                invokable: false,
            },
            CapabilityEdge {
                from: "SolveInputs",
                to: "ReceiverSolution",
                function_path: "sidereon::solve_spp",
                name: "solve_spp",
                description: "Solve single SPP epoch",
                invokable: false,
            },
            CapabilityEdge {
                from: "ReceiverSolution",
                to: "PositionErrorMetrics",
                function_path: "sidereon::metrics_from_position_covariance",
                name: "metrics_from_position_covariance",
                description: "Compute CEP/R95 bounds from covariance",
                invokable: false,
            },
            CapabilityEdge {
                from: "TrackPoint",
                to: "TrackFilter",
                function_path: "sidereon_core::estimation::track::TrackFilter::from_position3",
                name: "from_position3",
                description: "Start position-only filter",
                invokable: false,
            },
            CapabilityEdge {
                from: "TrackFilter",
                to: "TrackRtsHistory",
                function_path: "sidereon_core::estimation::track::TrackFilter::predict_recorded",
                name: "predict_recorded",
                description: "Predict interval and append to RTS history",
                invokable: false,
            },
            CapabilityEdge {
                from: "TrackRtsHistory",
                to: "TrackRtsHistory",
                function_path:
                    "sidereon_core::estimation::track::TrackFilter::update_position_recorded",
                name: "update_position_recorded",
                description: "Apply measured position and append to RTS history",
                invokable: false,
            },
            CapabilityEdge {
                from: "TrackRtsHistory",
                to: "TrackRtsHistory",
                function_path: "sidereon_core::estimation::track::smooth_track_rts",
                name: "smooth_track_rts",
                description: "RTS smooth complete track history",
                invokable: false,
            },
            CapabilityEdge {
                from: "TleSet",
                to: "PredictedPass",
                function_path: "sidereon::passes::predict_passes",
                name: "predict_passes",
                description: "Predict station pass windows from elements",
                invokable: false,
            },
            CapabilityEdge {
                from: "GroundStation",
                to: "PredictedPass",
                function_path: "sidereon::passes::predict_passes",
                name: "predict_passes",
                description: "Predict station pass windows from station context",
                invokable: false,
            },
        ];

        let invocations = [
            (
                "solve_rinex",
                ToolInvocation {
                    name: "solve_rinex",
                    function_path: "solve_rinex",
                    description: "Run SPP over RINEX OBS with NAV and optional SP3",
                    schema: solve_rinex_schema(),
                    function: solve_rinex_invocation,
                },
            ),
            (
                "qc_log",
                ToolInvocation {
                    name: "qc_log",
                    function_path: "qc_log",
                    description: "RINEX OBS lint and QC",
                    schema: qc_log_schema(),
                    function: qc_log_invocation,
                },
            ),
            (
                "error_metrics",
                ToolInvocation {
                    name: "error_metrics",
                    function_path: "error_metrics",
                    description: "Covariance-derived position metrics for ENU covariance",
                    schema: error_metrics_schema(),
                    function: error_metrics_invocation,
                },
            ),
            (
                "inspect_file",
                ToolInvocation {
                    name: "inspect_file",
                    function_path: "inspect_file",
                    description: "Inspect OBS/NAV/SP3/ANTEX/TLE from file",
                    schema: inspect_file_schema(),
                    function: inspect_file_invocation,
                },
            ),
            (
                "clean_track",
                ToolInvocation {
                    name: "clean_track",
                    function_path: "clean_track",
                    description: "Filter and RTS-smooth a 3D point list",
                    schema: clean_track_schema(),
                    function: clean_track_invocation,
                },
            ),
            (
                "predict_passes",
                ToolInvocation {
                    name: "predict_passes",
                    function_path: "predict_passes",
                    description: "Predict visible passes from TLE and station location",
                    schema: predict_passes_schema(),
                    function: predict_passes_invocation,
                },
            ),
        ]
        .into_iter()
        .collect();

        Self {
            profile,
            nodes,
            edges,
            tool_invocations: invocations,
        }
    }

    /// Whether the profile lists and dispatches this tool.
    fn tool_visible(&self, tool: &ToolInvocation) -> bool {
        self.profile.allows_tool(tool.function_path)
    }

    /// Whether the profile shows this edge; both endpoints must be visible.
    fn edge_visible(&self, edge: &CapabilityEdge) -> bool {
        self.profile.allows_node(edge.from) && self.profile.allows_node(edge.to)
    }

    fn visible_tools(&self) -> impl Iterator<Item = &ToolInvocation> {
        self.tool_invocations
            .values()
            .filter(|tool| self.tool_visible(tool))
    }

    fn visible_edges(&self) -> impl Iterator<Item = &CapabilityEdge> {
        self.edges.iter().filter(|edge| self.edge_visible(edge))
    }

    fn visible_tool_named(&self, name: &str) -> Option<&ToolInvocation> {
        self.tool_invocations
            .get(name)
            .filter(|tool| self.tool_visible(tool))
    }

    fn visible_tool_at(&self, function_path: &str) -> Option<&ToolInvocation> {
        self.visible_tools()
            .find(|tool| tool.function_path == function_path)
    }

    fn tool_list(&self) -> Vec<Value> {
        self.visible_tools()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.schema,
                })
            })
            .collect()
    }

    fn capability_map(&self) -> Value {
        let nodes = self
            .nodes
            .iter()
            .filter(|node| self.profile.allows_node(node))
            .map(|node| json!({"node": node}));

        let edges = self.visible_edges().map(edge_json);

        json!({"nodes": nodes.collect::<Vec<_>>(), "edges": edges.collect::<Vec<_>>()})
    }

    fn operations_on(&self, node: &str) -> Vec<Value> {
        self.visible_edges()
            .filter(|edge| edge.from == node || edge.to == node)
            .map(edge_json)
            .collect()
    }

    #[allow(clippy::wrong_self_convention)]
    fn from_format(&self, needle: &str) -> Vec<String> {
        let needle = needle.to_lowercase();
        self.visible_edges()
            .filter(|edge| {
                edge.from.to_lowercase().contains(&needle)
                    || edge.to.to_lowercase().contains(&needle)
                    || edge.name.to_lowercase().contains(&needle)
                    || edge.description.to_lowercase().contains(&needle)
            })
            .map(|edge| edge.function_path.to_string())
            .collect()
    }

    fn path(&self, from: &str, to: &str) -> Option<Vec<String>> {
        if !self.profile.allows_node(from) || !self.profile.allows_node(to) {
            return None;
        }

        let mut queue = VecDeque::new();
        let mut prev: HashMap<String, String> = HashMap::new();
        let mut via: HashMap<String, String> = HashMap::new();

        queue.push_back(from.to_string());
        prev.insert(from.to_string(), String::new());

        while let Some(current) = queue.pop_front() {
            if current == to {
                let mut out = Vec::new();
                let mut cursor = to.to_string();
                while let Some(parent) = prev.get(&cursor) {
                    if parent.is_empty() {
                        break;
                    }
                    out.push(via.get(&cursor).cloned().unwrap_or_default());
                    cursor = parent.clone();
                }
                out.reverse();
                return Some(out);
            }

            for edge in self.visible_edges().filter(|edge| edge.from == current) {
                if !prev.contains_key(edge.to) {
                    prev.insert(edge.to.to_string(), current.clone());
                    via.insert(edge.to.to_string(), edge.function_path.to_string());
                    queue.push_back(edge.to.to_string());
                }
            }
        }

        None
    }

    /// Describe a tool or graph edge the profile shows. Entries outside the
    /// profile are reported exactly like unregistered ones.
    fn describe(&self, function_path: &str) -> Option<Value> {
        self.visible_tool_at(function_path)
            .map(|tool| json!({"tool": tool.name, "schema": tool.schema, "function_path": tool.function_path}))
            .or_else(|| {
                self.visible_edges()
                    .find(|edge| edge.function_path == function_path)
                    .map(|edge| json!({
                        "function_path": edge.function_path,
                        "name": edge.name,
                        "from": edge.from,
                        "to": edge.to,
                        "description": edge.description
                    }))
            })
    }

    fn entry_for_path(&self, function_path: &str) -> Value {
        self.describe(function_path)
            .unwrap_or_else(|| json!({"function_path": function_path, "status": "unregistered"}))
    }

    fn invoke(&self, function_path: &str, params: Value) -> Result<Value> {
        let tool = self
            .visible_tool_at(function_path)
            .ok_or_else(|| anyhow::anyhow!("{} not invokable in v1", function_path))?;
        (tool.function)(params)
    }
}

fn edge_json(edge: &CapabilityEdge) -> Value {
    json!({
        "from": edge.from,
        "to": edge.to,
        "function_path": edge.function_path,
        "name": edge.name,
        "description": edge.description,
        "invokable": edge.invokable,
    })
}

#[derive(Debug, Deserialize)]
struct SolveRinexParams {
    obs_path: String,
    nav_path: Option<String>,
    sp3_path: Option<String>,
}

fn solve_rinex_invocation(raw: Value) -> Result<Value> {
    let params: SolveRinexParams = serde_json::from_value(raw)?;
    let nav_path = params
        .nav_path
        .ok_or_else(|| anyhow::anyhow!("nav_path is required for solve_rinex"))?;
    let report = solve_rinex_report(
        Path::new(&params.obs_path),
        Path::new(&nav_path),
        params.sp3_path.as_deref().map(Path::new),
    )?;
    Ok(serde_json::to_value(report)?)
}

fn solve_rinex_schema() -> Value {
    json!({
        "type": "object",
        "required": ["obs_path", "nav_path"],
        "properties": {
            "obs_path": {"type": "string"},
            "nav_path": {"type": "string"},
            "sp3_path": {"type": ["string", "null"]}
        }
    })
}

#[derive(Debug, Deserialize)]
struct QcLogParams {
    obs_path: String,
}

fn qc_log_invocation(raw: Value) -> Result<Value> {
    let params: QcLogParams = serde_json::from_value(raw)?;
    let report = qc_log_report(Path::new(&params.obs_path))?;
    Ok(serde_json::to_value(report)?)
}

fn qc_log_schema() -> Value {
    json!({
        "type": "object",
        "required": ["obs_path"],
        "properties": {
            "obs_path": {"type": "string"}
        }
    })
}

#[derive(Debug, Deserialize)]
struct ErrorMetricsParams {
    enu_covariance_3x3: [[f64; 3]; 3],
}

fn error_metrics_invocation(raw: Value) -> Result<Value> {
    let params: ErrorMetricsParams = serde_json::from_value(raw)?;

    match metrics_from_enu_covariance_m2(params.enu_covariance_3x3) {
        Ok(metrics) => {
            let horizontal = match horizontal_radius_at(params.enu_covariance_3x3, 0.95) {
                Ok(value) => value,
                Err(err) => {
                    return Ok(json!({
                        "validity_flag": false,
                        "input": {
                            "enu_covariance_3x3": params.enu_covariance_3x3,
                            "probability": 0.95,
                        },
                        "error": format!("{:?}", err),
                    }));
                }
            };
            let vertical = match vertical_radius_at(params.enu_covariance_3x3[2][2], 0.95) {
                Ok(value) => value,
                Err(err) => {
                    return Ok(json!({
                        "validity_flag": false,
                        "input": {
                            "enu_covariance_3x3": params.enu_covariance_3x3,
                            "probability": 0.95,
                        },
                        "error": format!("{:?}", err),
                    }));
                }
            };
            let spherical = match spherical_radius_at(params.enu_covariance_3x3, 0.95) {
                Ok(value) => value,
                Err(err) => {
                    return Ok(json!({
                        "validity_flag": false,
                        "input": {
                            "enu_covariance_3x3": params.enu_covariance_3x3,
                            "probability": 0.95,
                        },
                        "error": format!("{:?}", err),
                    }));
                }
            };
            Ok(json!({
                "validity_flag": true,
                "input": {
                    "enu_covariance_3x3": params.enu_covariance_3x3,
                    "probability": 0.95,
                },
                "metrics": {
                    "cep_m": metrics.cep_m.radius_m,
                    "r95_m": metrics.r95_m.radius_m,
                    "r99_m": metrics.r99_m.radius_m,
                    "sigma_e_m": metrics.sigma_e_m,
                    "sigma_n_m": metrics.sigma_n_m,
                    "sigma_u_m": metrics.sigma_u_m,
                    "ellipse_semi_major_m": metrics.ellipse.semi_major_m,
                    "ellipse_semi_minor_m": metrics.ellipse.semi_minor_m,
                    "ellipse_orientation_deg": rad_to_deg_ref(metrics.ellipse.orientation_rad),
                    "drms_m": metrics.drms_m,
                    "two_drms_m": metrics.two_drms_m,
                    "vep_m": metrics.vep_m,
                    "sep_m": metrics.sep_m.radius_m,
                    "mrse_m": metrics.mrse_m,
                    "horizontal_radius_m": horizontal.radius_m,
                    "vertical_radius_m": vertical,
                    "spherical_radius_m": spherical.radius_m,
                }
            }))
        }
        Err(error) => Ok(json!({
            "validity_flag": false,
            "input": {
                "enu_covariance_3x3": params.enu_covariance_3x3,
                "probability": 0.95,
            },
            "error": format!("{:?}", error),
        })),
    }
}

fn error_metrics_schema() -> Value {
    json!({
        "type": "object",
        "required": ["enu_covariance_3x3"],
        "properties": {
            "enu_covariance_3x3": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {
                    "type": "array",
                    "minItems": 3,
                    "maxItems": 3,
                    "items": {"type": "number"}
                }
            }
        }
    })
}

#[derive(Debug, Deserialize)]
struct InspectFileParams {
    path: String,
}

fn inspect_file_invocation(raw: Value) -> Result<Value> {
    let params: InspectFileParams = serde_json::from_value(raw)?;
    let path = Path::new(&params.path);
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let Ok(text) = std::str::from_utf8(&bytes) else {
        bail!(
            "unrecognized file type: {} is not UTF-8 text",
            path.display()
        );
    };
    // The format is recognized from its own identifying text, then only that
    // format's parser runs, so a malformed file reports its parse error.
    let Some(format) = detect_format(text) else {
        bail!("unrecognized file type: {}", path.display());
    };
    let parse_context = || format!("parse {} {}", format.label(), path.display());
    let path_text = path.display().to_string();
    match format {
        DetectedFormat::RinexObs => {
            parse_rinex_obs(text).with_context(parse_context)?;
            Ok(json!({"path": path_text, "type": "RINEX OBS"}))
        }
        DetectedFormat::Crinex => {
            let decoded = decode_crinex(text).with_context(parse_context)?;
            parse_rinex_obs(&decoded).with_context(parse_context)?;
            Ok(json!({"path": path_text, "type": "RINEX OBS (CRINEX)"}))
        }
        DetectedFormat::RinexNav => {
            let nav = parse_rinex_nav(text).with_context(parse_context)?;
            let mut report = serde_json::Map::new();
            report.insert("path".into(), json!(path_text));
            report.insert("type".into(), json!("RINEX NAV"));
            report.extend(NavSummary::new(&nav).json_fields());
            Ok(Value::Object(report))
        }
        DetectedFormat::RinexOther(kind) => bail!(
            "unsupported file type: {} is RINEX file type {kind:?}, which inspect does not read",
            path.display()
        ),
        DetectedFormat::Antex => {
            let antex = parse_antex(text).with_context(parse_context)?;
            Ok(json!({
                "path": path_text,
                "type": "ANTEX",
                "antennas": antex.antennas.len(),
                "skipped_records": antex.skipped_records(),
            }))
        }
        DetectedFormat::Sp3 => {
            let sp3 = load_sp3(&bytes).with_context(parse_context)?;
            Ok(json!({
                "path": path_text,
                "type": "SP3",
                "epoch_count": sp3.epoch_count(),
                "satellite_count": sp3.satellites().len(),
            }))
        }
        DetectedFormat::Tle => {
            let file = sgp4::parse_tle_file_with_policy(
                text,
                sgp4::OpsMode::Improved,
                sidereon::astro::tle::TlePolicy::Lenient,
            );
            let findings = tle_rejection_lines(&file);
            if file.satellites.is_empty() {
                bail!(
                    "{}: no element set parsed\n{}",
                    parse_context(),
                    findings.join("\n")
                );
            }
            let entries: Vec<Value> = file
                .satellites
                .iter()
                .map(|satellite| {
                    json!({
                        "catalog": satellite.satellite.line1().get(2..7).unwrap_or("").trim(),
                        "line": satellite.line_number,
                    })
                })
                .collect();
            Ok(json!({
                "path": path_text,
                "type": "TLE",
                "info": {
                    "pairs": file.satellites.len(),
                    "skipped": file.rejected.len(),
                    "entries": entries,
                    "rejected": rejected_tle_records(&file),
                    "findings": findings,
                }
            }))
        }
    }
}

fn inspect_file_schema() -> Value {
    json!({
        "type": "object",
        "required": ["path"],
        "properties": {
            "path": {"type": "string"}
        }
    })
}

#[derive(Debug, Deserialize)]
struct CleanTrackPoint {
    t_s: f64,
    position_m: [f64; 3],
    covariance_m2: [[f64; 3]; 3],
}

/// Variance in m^2/s^2 of each initial velocity component when none is given.
const DEFAULT_INITIAL_VELOCITY_VARIANCE_M2_S2: f64 = 4.0;
/// White acceleration variance spectral density in m^2/s^3 when none is given.
const DEFAULT_ACCELERATION_VARIANCE_M2_S3: f64 = 1.0e-4;

#[derive(Debug, Deserialize)]
struct CleanTrackParams {
    points: Vec<CleanTrackPoint>,
    /// Variance in m^2/s^2 of each component of the zero initial velocity.
    initial_velocity_variance_m2_s2: Option<f64>,
    /// Alias of `initial_velocity_variance_m2_s2`; the value is a variance in
    /// m^2/s^2.
    initial_velocity_m2_s: Option<f64>,
    acceleration_variance_m2_s3: Option<f64>,
}

impl CleanTrackParams {
    fn initial_velocity_variance_m2_s2(&self) -> Result<f64> {
        let (key, value) = match (
            self.initial_velocity_variance_m2_s2,
            self.initial_velocity_m2_s,
        ) {
            (Some(_), Some(_)) => bail!(
                "supply initial_velocity_variance_m2_s2 or its alias initial_velocity_m2_s, not both"
            ),
            (Some(value), None) => ("initial_velocity_variance_m2_s2", value),
            (None, Some(value)) => ("initial_velocity_m2_s", value),
            (None, None) => return Ok(DEFAULT_INITIAL_VELOCITY_VARIANCE_M2_S2),
        };
        nonnegative(key, value)
    }

    fn acceleration_variance_m2_s3(&self) -> Result<f64> {
        match self.acceleration_variance_m2_s3 {
            Some(value) => nonnegative("acceleration_variance_m2_s3", value),
            None => Ok(DEFAULT_ACCELERATION_VARIANCE_M2_S3),
        }
    }
}

fn nonnegative(key: &str, value: f64) -> Result<f64> {
    if value >= 0.0 {
        Ok(value)
    } else {
        bail!("{key} must be nonnegative")
    }
}

fn clean_track_invocation(raw: Value) -> Result<Value> {
    let params: CleanTrackParams = serde_json::from_value(raw)?;
    let initial_velocity_variance_m2_s2 = params.initial_velocity_variance_m2_s2()?;
    let acceleration_variance_m2_s3 = params.acceleration_variance_m2_s3()?;
    let first = params
        .points
        .first()
        .ok_or_else(|| anyhow::anyhow!("clean_track requires at least one point"))?;

    let mut filter = TrackFilter::from_position3(
        TrackCoordinateFrame::Ecef,
        first.t_s,
        first.position_m,
        first.covariance_m2,
        initial_velocity_variance_m2_s2,
        acceleration_variance_m2_s3,
    )
    .map_err(|error| anyhow::anyhow!("build track filter: {error}"))?;

    let mut history = TrackRtsHistoryBuilder::from_filter(&filter)
        .map_err(|error| anyhow::anyhow!("start history: {error}"))?;

    let mut filtered = Vec::new();
    filtered.push(json!({"t_s": first.t_s, "position_m": first.position_m}));

    for point in &params.points[1..] {
        let dt = point.t_s - filter.state().t_s;
        if dt <= 0.0 {
            bail!("points must be strictly increasing in t_s");
        }
        filter
            .predict_recorded(dt, &mut history)
            .map_err(|error| anyhow::anyhow!("predict: {error}"))?;
        filter
            .update_position_recorded(
                &point.position_m,
                &matrix3_rows(point.covariance_m2),
                &mut history,
            )
            .map_err(|error| anyhow::anyhow!("update: {error}"))?;
        filtered.push(json!({"t_s": point.t_s, "position_m": filter.state().position3_m().unwrap_or([0.0; 3])}));
    }

    let smoothed = smooth_track_rts(&history.finish()?)
        .map_err(|error| anyhow::anyhow!("smooth track: {error}"))?;
    let smoothed_points = smoothed
        .epochs
        .iter()
        .map(|epoch| {
            json!({
                "t_s": epoch.t_s,
                "position_m": epoch.state.position3_m().unwrap_or([0.0; 3]),
                "position_covariance_m2": epoch.state.position_covariance3_m2().ok(),
            })
        })
        .collect::<Vec<_>>();

    Ok(json!({
        "filtered": filtered,
        "smoothed": smoothed_points,
        "filtered_count": filtered.len(),
        "smoothed_count": smoothed_points.len(),
    }))
}

fn clean_track_schema() -> Value {
    json!({
        "type": "object",
        "required": ["points"],
        "not": {"required": ["initial_velocity_variance_m2_s2", "initial_velocity_m2_s"]},
        "properties": {
            "points": {
                "type": "array",
                "minItems": 1,
                "description": "Position fixes in strictly increasing t_s order. The first fix starts the filter; each later fix is predicted to and applied in turn.",
                "items": {
                    "type": "object",
                    "required": ["t_s", "position_m", "covariance_m2"],
                    "properties": {
                        "t_s": {
                            "type": "number",
                            "description": "Epoch in seconds. Each point's t_s must be strictly greater than the previous point's."
                        },
                        "position_m": {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 3,
                            "items": {"type": "number"}
                        },
                        "covariance_m2": {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 3,
                            "items": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {"type": "number"}
                            }
                        }
                    }
                }
            },
            "initial_velocity_variance_m2_s2": {
                "type": "number",
                "minimum": 0.0,
                "default": DEFAULT_INITIAL_VELOCITY_VARIANCE_M2_S2,
                "description": "Variance in m^2/s^2 of each component of the initial velocity, which starts at zero. Supply this key or initial_velocity_m2_s, not both."
            },
            "initial_velocity_m2_s": {
                "type": "number",
                "minimum": 0.0,
                "description": "Alias of initial_velocity_variance_m2_s2. The value is a velocity variance in m^2/s^2, not a speed. Supply this key or initial_velocity_variance_m2_s2, not both."
            },
            "acceleration_variance_m2_s3": {
                "type": "number",
                "minimum": 0.0,
                "default": DEFAULT_ACCELERATION_VARIANCE_M2_S3,
                "description": "White acceleration variance spectral density in m^2/s^3."
            }
        }
    })
}

#[derive(Debug, Deserialize)]
struct PredictPassesParams {
    tle_path: String,
    lat_deg: f64,
    lon_deg: f64,
    height_m: f64,
    hours: f64,
}

fn predict_passes_invocation(raw: Value) -> Result<Value> {
    let now = i64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("system time")?
            .as_micros(),
    )
    .context("unix micros out of range")?;
    predict_passes_invocation_at(raw, now)
}

#[derive(Debug, PartialEq, Eq)]
enum PassInputError {
    InvalidHours,
    DurationOutOfRange,
    EndpointOutOfRange,
    NoElementSet(Vec<String>),
}

impl std::fmt::Display for PassInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidHours => f.write_str("hours must be finite and > 0"),
            Self::DurationOutOfRange => f.write_str(
                "duration to the nearest microsecond must be at least one and fit in signed 64-bit microseconds",
            ),
            Self::EndpointOutOfRange => {
                f.write_str("window end does not fit in signed 64-bit Unix microseconds")
            }
            Self::NoElementSet(findings) => {
                f.write_str("no element set parsed")?;
                for finding in findings {
                    write!(f, "\n{finding}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for PassInputError {}

fn pass_window_end(start: i64, hours: f64) -> std::result::Result<i64, PassInputError> {
    if !hours.is_finite() || hours <= 0.0 {
        return Err(PassInputError::InvalidHours);
    }
    let duration = (hours * 3_600_000_000.0).round();
    // i64::MAX converts to 2^63 as f64, so the upper bound is exclusive.
    if !(1.0..i64::MAX as f64).contains(&duration) {
        return Err(PassInputError::DurationOutOfRange);
    }
    start
        .checked_add(duration as i64)
        .ok_or(PassInputError::EndpointOutOfRange)
}

fn predict_passes_invocation_at(raw: Value, start_us: i64) -> Result<Value> {
    let params: PredictPassesParams = serde_json::from_value(raw)?;
    let start = UtcInstant::from_unix_microseconds(start_us);
    let end = UtcInstant::from_unix_microseconds(pass_window_end(start_us, params.hours)?);
    let path = Path::new(&params.tle_path);
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let file = sgp4::parse_tle_file_with_policy(&text, sgp4::OpsMode::Improved, TlePolicy::Lenient);
    let findings = tle_rejection_lines(&file);
    if file.satellites.is_empty() {
        return Err(PassInputError::NoElementSet(findings).into());
    }

    let station = GroundStation {
        latitude_deg: params.lat_deg,
        longitude_deg: params.lon_deg,
        altitude_m: params.height_m,
    };
    let options = PassPredictionOptions::default();

    let mut satellites = Vec::with_capacity(file.satellites.len());
    for (index, record) in file.satellites.iter().enumerate() {
        let satellite = &record.satellite;
        let parsed =
            tle::parse_with_policy(satellite.line1(), satellite.line2(), TlePolicy::Lenient)
                .context("parse tle")?;
        let elements = parsed
            .elements
            .to_element_set()
            .context("tle to element set")?;
        let passes = match passes::predict_passes(&elements, station, start, end, options) {
            Ok(passes) => passes,
            // SGP4 refuses these elements; the other satellites of the file keep their passes.
            Err(error) if error.sgp4_code().is_some() => {
                satellites.push(json!({
                    "index": index,
                    "catalog": parsed.elements.catalog_number.to_string(),
                    "error": error.to_string(),
                }));
                continue;
            }
            Err(
                error @ (PassError::Ut1OutsideCoverage(_)
                | PassError::InvalidInput {
                    field: "datetime", ..
                }),
            ) => return Err(error.into()),
            Err(error) => return Err(anyhow::Error::new(error).context("predict passes")),
        };
        satellites.push(json!({
            "index": index,
            "catalog": parsed.elements.catalog_number.to_string(),
            "pass_count": passes.len(),
            "passes": passes
                .into_iter()
                .map(|entry| json!({
                    "rise_unix_microseconds": entry.rise.unix_microseconds(),
                    "set_unix_microseconds": entry.set.unix_microseconds(),
                    "max_elevation_deg": entry.max_elevation_deg,
                    "max_elevation_time_unix_microseconds": entry.max_elevation_time.unix_microseconds()
                }))
                .collect::<Vec<_>>()
        }));
    }

    Ok(json!({
        "station": {
            "lat_deg": params.lat_deg,
            "lon_deg": params.lon_deg,
            "height_m": params.height_m,
        },
        "window_hours": params.hours,
        "window": {
            "start_unix_microseconds": start.unix_microseconds(),
            "end_unix_microseconds": end.unix_microseconds(),
        },
        "options": {
            "min_elevation_deg": options.min_elevation_deg,
            "step_seconds": options.step_seconds,
        },
        "satellites": satellites,
        "satellite_count": satellites.len(),
        "skipped": file.skipped(),
        "rejected": rejected_tle_records(&file),
        "findings": findings,
    }))
}

fn predict_passes_schema() -> Value {
    json!({
        "type": "object",
        "required": ["tle_path", "lat_deg", "lon_deg", "height_m", "hours"],
        "properties": {
            "tle_path": {"type": "string"},
            "lat_deg": {"type": "number", "minimum": -90.0, "maximum": 90.0},
            "lon_deg": {"type": "number", "minimum": -180.0, "maximum": 180.0},
            "height_m": {"type": "number"},
            "hours": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": "The duration to the nearest microsecond must be at least one. Both the duration and the resulting Unix endpoint must fit in signed 64-bit microseconds."
            }
        }
    })
}

fn matrix3_rows(matrix: [[f64; 3]; 3]) -> Vec<Vec<f64>> {
    matrix.iter().map(|row| row.to_vec()).collect()
}

fn rejected_tle_records(file: &sgp4::TleFile) -> Vec<Value> {
    file.rejected
        .iter()
        .map(|rejected| {
            json!({
                "line": rejected.line_number,
                "name": rejected.name,
                "reason": rejected.issue.to_string(),
            })
        })
        .collect()
}

#[derive(Clone)]
struct ResourceDoc {
    uri: &'static str,
    name: &'static str,
    text: &'static str,
}

struct Layer3Resources;

impl Layer3Resources {
    fn all() -> Vec<ResourceDoc> {
        vec![
            ResourceDoc {
                uri: "sidereon://docs/concepts/frames-time-scales",
                name: "Frames and time scales",
                text: "Coordinate paths use ENU and ECEF in core types. Pass planning takes UTC Unix microseconds and uses internal time scales for prediction. solve_rinex reads each RINEX OBS epoch in the time system of its header (TIME OF FIRST OBS, GPS when blank, GLO read as UTC). It converts the epoch to GPS time for broadcast ephemerides, broadcast ionosphere coefficients and the GPS second and day of year, and to the SP3 product's declared time system for precise orbits and clocks (SP3 GLO is UTC + 3 h). Reported epoch times are the OBS labels as written, in the file's own time system.",
            },
            ResourceDoc {
                uri: "sidereon://docs/concepts/cep-r95",
                name: "CEP and R95",
                text: "Derived metrics include CEP, R95, R99, DRMS, 2DRMS and related metrics. validity_flag is false for invalid covariance input.",
            },
            ResourceDoc {
                uri: "sidereon://docs/concepts/product-expectations",
                name: "Product file expectations",
                text: "solve_rinex consumes RINEX OBS + NAV and optional SP3. inspect_file accepts RINEX OBS/NAV, SP3, ANTEX, and TLE formats.",
            },
            ResourceDoc {
                uri: "sidereon://docs/capability-map",
                name: "Capability map",
                text: "Call capability/map for the current profile nodes and edges.",
            },
            ResourceDoc {
                uri: "sidereon://docs/capability-map.json",
                name: "Capability map JSON",
                text: "Same data as capability/map as plain JSON.",
            },
        ]
    }

    fn all_list() -> Vec<Value> {
        Self::all()
            .into_iter()
            .map(|doc| json!({"uri": doc.uri, "name": doc.name}))
            .collect()
    }

    fn read(uri: &str, graph: &CapabilityGraph) -> Option<Value> {
        match uri {
            "sidereon://docs/capability-map" | "sidereon://docs/capability-map.json" => {
                Some(graph.capability_map())
            }
            _ => Self::all()
                .into_iter()
                .find(|doc| doc.uri == uri)
                .map(|doc| json!({"uri": doc.uri, "name": doc.name, "text": doc.text})),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::path::PathBuf;

    fn fixture(parts: &[&str]) -> PathBuf {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../sidereon-core/tests/fixtures");
        for part in parts {
            path.push(part);
        }
        path
    }

    const LONDON_START_US: i64 = 1_734_566_400_000_000;
    const ONE_MICROSECOND_HOURS: f64 = 1.0 / 3_600_000_000.0;

    fn iss_december_reference() -> Value {
        let fixture = fixture(&["skyfield_events.json"]);
        let reference: Value =
            serde_json::from_slice(&std::fs::read(fixture).expect("event fixture"))
                .expect("event JSON");
        reference["special_pass_windows"]["iss_december"].clone()
    }

    fn london_pass_args(path: &Path, hours: f64) -> Value {
        json!({
            "tle_path": path,
            "lat_deg": 51.5074,
            "lon_deg": -0.1278,
            "height_m": 11.0,
            "hours": hours,
        })
    }

    fn london_passes(text: &str, hours: f64) -> Result<Value> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = std::env::temp_dir().join(format!(
            "sidereon-passes-{}-{nonce}.tle",
            std::process::id()
        ));
        std::fs::write(&path, text)?;
        let result = predict_passes_invocation_at(london_pass_args(&path, hours), LONDON_START_US);
        std::fs::remove_file(path)?;
        result
    }

    fn assert_london_pass(satellite: &Value, events: &Value) {
        assert_eq!(satellite["pass_count"], 1);
        assert_eq!(satellite["passes"].as_array().unwrap().len(), 1);
        let pass = &satellite["passes"][0];
        assert_eq!(pass["rise_unix_microseconds"], events[0][0]);
        assert_eq!(pass["max_elevation_time_unix_microseconds"], events[1][0]);
        assert_eq!(pass["set_unix_microseconds"], events[2][0]);
        assert_eq!(
            pass["max_elevation_deg"].as_f64().unwrap().to_bits(),
            u64::from_str_radix(events[1][2].as_str().unwrap(), 16).unwrap()
        );
    }

    #[test]
    fn predict_passes_uses_skyfield_events_for_the_default_search() {
        let reference = iss_december_reference();
        let line1 = reference["tle"][0].as_str().unwrap();
        let line2 = reference["tle"][1].as_str().unwrap();
        let text = format!("{line1}\n{line2}\n");
        let report = london_passes(&text, 12.0).unwrap();
        assert_eq!(
            report["options"],
            json!({"min_elevation_deg": 0.0, "step_seconds": 0})
        );
        assert_eq!(
            report["window"]["start_unix_microseconds"],
            reference["window"]["start_unix_us"]
        );
        assert_eq!(
            report["window"]["end_unix_microseconds"],
            reference["window"]["end_unix_us"]
        );
        assert_eq!(report["satellite_count"], 1);
        let satellite = &report["satellites"][0];
        assert_eq!(satellite["catalog"], "25544");
        assert_london_pass(satellite, &reference["events"]);

        let no_pass = london_passes(&text, ONE_MICROSECOND_HOURS).unwrap();
        assert_eq!(no_pass["satellite_count"], 1);
        assert_eq!(no_pass["satellites"][0]["catalog"], "25544");
        assert_eq!(no_pass["satellites"][0]["pass_count"], 0);
        assert_eq!(no_pass["satellites"][0]["passes"], json!([]));
    }

    #[test]
    fn predict_passes_checks_the_microsecond_window() {
        for (hours, expected) in [
            (1.0e10, PassInputError::DurationOutOfRange),
            (
                i64::MAX as f64 / 3_600_000_000.0,
                PassInputError::DurationOutOfRange,
            ),
            (2_561_666_666.0, PassInputError::EndpointOutOfRange),
            (
                0.49 * ONE_MICROSECOND_HOURS,
                PassInputError::DurationOutOfRange,
            ),
        ] {
            let error = predict_passes_invocation_at(
                london_pass_args(Path::new(""), hours),
                LONDON_START_US,
            )
            .unwrap_err();
            assert_eq!(error.downcast_ref::<PassInputError>(), Some(&expected));
        }
        for hours in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert_eq!(
                pass_window_end(LONDON_START_US, hours),
                Err(PassInputError::InvalidHours)
            );
        }
        assert_eq!(
            pass_window_end(LONDON_START_US, ONE_MICROSECOND_HOURS),
            Ok(LONDON_START_US + 1)
        );
        assert_eq!(
            pass_window_end(i64::MAX - 1, ONE_MICROSECOND_HOURS),
            Ok(i64::MAX)
        );
        assert_eq!(
            pass_window_end(i64::MAX, ONE_MICROSECOND_HOURS),
            Err(PassInputError::EndpointOutOfRange)
        );
    }

    #[test]
    fn predict_passes_reports_ut1_and_calendar_window_errors() {
        let mut graph = CapabilityGraph::v1(Profile::All);
        let tool = graph.tool_invocations.get_mut("predict_passes").unwrap();
        tool.function = |raw| {
            // 2026-12-14 00:00 UTC.
            predict_passes_invocation_at(raw, 1_797_206_400_000_000)
        };
        let tle = fixture(&["omm", "25544.tle"]);
        for (hours, message) in [
            (
                10_000.0,
                "pass search reads UT1 outside the table: instant follows the UT1 table coverage",
            ),
            (1.0e9, "invalid pass input datetime: invalid UTC instant"),
        ] {
            let response = handle_request(
                request(
                    "tools/call",
                    json!({"name": "predict_passes", "arguments": london_pass_args(&tle, hours)}),
                ),
                &graph,
            );
            assert!(response.error.is_none());
            let result = response.result.unwrap();
            assert_eq!(result["isError"], true);
            assert_eq!(
                result["content"],
                json!([{"type": "text", "text": message}])
            );
        }
    }

    #[test]
    fn predict_passes_rejects_files_without_accepted_elements() {
        let reference = iss_december_reference();
        for (text, findings) in [
            (
                reference["tle"][0].as_str().unwrap(),
                vec!["rejected: line 1: line 1 is not followed by a line 2".to_string()],
            ),
            (
                reference["tle"][1].as_str().unwrap(),
                vec!["rejected: line 1: line 2 is not preceded by a line 1".to_string()],
            ),
            ("", vec![]),
        ] {
            let error = london_passes(text, 12.0).unwrap_err();
            assert_eq!(
                error.downcast::<PassInputError>().unwrap(),
                PassInputError::NoElementSet(findings)
            );
        }
    }

    #[test]
    fn predict_passes_keeps_accepted_satellites_in_file_order() {
        let reference = iss_december_reference();
        let line1 = reference["tle"][0].as_str().unwrap();
        let line2 = reference["tle"][1].as_str().unwrap();
        let next_line1 = format!("{}4", line1[..68].replacen("25544", "25545", 1));
        let next_line2 = line2.replacen("25544", "25545", 1);
        let text =
            format!("0 ISS\n{line1}\n{line2}\nBroken\n{line1}\n{next_line1}\n{next_line2}\n");
        let report = london_passes(&text, 12.0).unwrap();
        assert_eq!(report["satellite_count"], 2);
        assert_eq!(report["skipped"], 1);
        assert_eq!(
            report["rejected"],
            json!([{
                "line": 4,
                "name": "Broken",
                "reason": "line 1 is not followed by a line 2",
            }])
        );
        assert_eq!(report["findings"], json!([
            "checksum_warning: record at line 6: line 2 checksum digit 7 does not match the computed checksum 8",
            "rejected: line 4 (Broken): line 1 is not followed by a line 2",
        ]));
        let satellites = report["satellites"].as_array().unwrap();
        assert_eq!(satellites.len(), 2);
        for (index, (satellite, catalog)) in satellites.iter().zip(["25544", "25545"]).enumerate() {
            assert_eq!(satellite["index"], index);
            assert_eq!(satellite["catalog"], catalog);
            assert_london_pass(satellite, &reference["events"]);
        }
    }

    #[test]
    fn predict_passes_reports_a_satellite_sgp4_refuses() {
        let reference = iss_december_reference();
        let line1 = reference["tle"][0].as_str().unwrap();
        let line2 = reference["tle"][1].as_str().unwrap();
        // At 17.9 revolutions a day the whole orbit lies inside the Earth.
        let mut refused = line2.to_string();
        refused.replace_range(52..63, "17.90000000");
        let text = format!("{line1}\n{refused}\n{line1}\n{line2}\n");
        let report = london_passes(&text, 12.0).unwrap();
        assert_eq!(report["satellite_count"], 2);
        let satellites = report["satellites"].as_array().unwrap();
        let error = satellites[0]["error"].as_str().unwrap();
        assert!(error.contains("SGP4 error"), "{error}");
        assert!(satellites[0].get("passes").is_none());
        assert_london_pass(&satellites[1], &reference["events"]);
    }

    #[test]
    fn solve_rinex_tool_matches_cli_output() {
        let obs = fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
        let nav = fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let sp3 = fixture(&["sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"]);

        let cli = solve_rinex_report(&obs, &nav, Some(&sp3)).expect("cli solve");
        let tool = solve_rinex_invocation(json!({
            "obs_path": obs.to_str().expect("obs"),
            "nav_path": nav.to_str().expect("nav"),
            "sp3_path": sp3.to_str().expect("sp3")
        }))
        .expect("tool");

        assert_eq!(serde_json::to_value(cli).expect("to json"), tool);
    }

    #[test]
    fn graph_integrity_test() {
        let graph = CapabilityGraph::v1(Profile::All);

        let nodes: HashSet<&'static str> = graph.nodes.iter().copied().collect();
        for edge in &graph.edges {
            assert!(nodes.contains(edge.from));
            assert!(nodes.contains(edge.to));
        }

        for edge in graph.edges.iter().filter(|edge| edge.invokable) {
            assert!(
                graph
                    .tool_invocations
                    .values()
                    .any(|tool| tool.function_path == edge.function_path),
                "{} missing dispatch",
                edge.function_path
            );
        }

        let path = graph
            .path("ObservationFile", "PositionErrorMetrics")
            .expect("path");
        assert_eq!(
            path,
            vec![
                "sidereon::spp_inputs_from_rinex_obs",
                "sidereon::solve_spp",
                "sidereon::metrics_from_position_covariance",
            ]
        );
    }

    #[test]
    fn schema_roundtrip() {
        let graph = CapabilityGraph::v1(Profile::All);
        let schema = graph.describe("solve_rinex").expect("schema");
        let _: Value = serde_json::from_value(schema).expect("json");
    }

    fn request(method: &str, params: Value) -> RpcRequest {
        RpcRequest {
            method: method.to_string(),
            id: Some(json!(1)),
            params: Some(params),
        }
    }

    #[test]
    fn mcp_initialize_returns_spec_shape() {
        let graph = CapabilityGraph::v1(Profile::All);
        let response = handle_request(
            request("initialize", json!({"protocolVersion": "2024-11-05"})),
            &graph,
        );
        let result = response.result.expect("result");
        assert_eq!(result["protocolVersion"], "2024-11-05");
        assert!(result["capabilities"]["tools"].is_object());
        assert!(result["capabilities"]["resources"].is_object());
        assert_eq!(result["serverInfo"]["name"], "sidereon");
        assert_eq!(result["serverInfo"]["version"], env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn mcp_tools_list_uses_camel_case_input_schema() {
        let graph = CapabilityGraph::v1(Profile::All);
        let response = handle_request(request("tools/list", json!({})), &graph);
        let result = response.result.expect("result");
        let tools = result["tools"].as_array().expect("tools array");
        assert!(!tools.is_empty());
        for tool in tools {
            assert!(
                tool["inputSchema"].is_object(),
                "missing inputSchema: {tool}"
            );
            assert!(tool.get("input_schema").is_none());
        }
        let solve = tools
            .iter()
            .find(|tool| tool["name"] == "solve_rinex")
            .expect("solve_rinex listed");
        let required = solve["inputSchema"]["required"]
            .as_array()
            .expect("required");
        assert!(required.contains(&json!("nav_path")));
    }

    #[test]
    fn mcp_tools_call_wraps_results_in_content() {
        let graph = CapabilityGraph::v1(Profile::All);
        let response = handle_request(
            request(
                "tools/call",
                json!({"name": "error_metrics", "arguments": {
                    "enu_covariance_3x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 4.0]],
                }}),
            ),
            &graph,
        );
        let result = response.result.expect("result");
        assert_eq!(result["isError"], false);
        let content = result["content"].as_array().expect("content array");
        assert_eq!(content[0]["type"], "text");
        assert!(content[0]["text"].is_string());
        assert!(result["structuredContent"].is_object());
    }

    #[test]
    fn mcp_tool_failures_are_is_error_content_not_protocol_errors() {
        let graph = CapabilityGraph::v1(Profile::All);
        let response = handle_request(
            request(
                "tools/call",
                json!({"name": "solve_rinex", "arguments": {
                    "obs_path": "/nonexistent.obs", "nav_path": "/nonexistent.nav",
                }}),
            ),
            &graph,
        );
        assert!(
            response.error.is_none(),
            "tool failure must not be a protocol error"
        );
        let result = response.result.expect("result");
        assert_eq!(result["isError"], true);
        assert!(result["content"][0]["text"].is_string());
    }

    #[test]
    fn mcp_unknown_tool_is_a_protocol_error() {
        let graph = CapabilityGraph::v1(Profile::All);
        let response = handle_request(
            request(
                "tools/call",
                json!({"name": "no_such_tool", "arguments": {}}),
            ),
            &graph,
        );
        assert!(response.result.is_none());
        assert!(response.error.is_some());
    }

    /// The time-scale resource describes how `solve_rinex` reads the observation
    /// time system and converts it for broadcast and precise products.
    #[test]
    fn mcp_time_scale_resource_describes_observation_and_product_time_systems() {
        let graph = CapabilityGraph::v1(Profile::All);
        let uri = "sidereon://docs/concepts/frames-time-scales";
        let response = handle_request(request("resources/read", json!({"uri": uri})), &graph);
        let result = response.result.expect("resource");
        assert_eq!(result["uri"], uri);
        let text = result["text"].as_str().expect("resource text");
        for needed in [
            "TIME OF FIRST OBS",
            "GPS when blank",
            "GLO read as UTC",
            "GPS time for broadcast ephemerides",
            "SP3 product's declared time system",
            "SP3 GLO is UTC + 3 h",
            "OBS labels as written",
        ] {
            assert!(text.contains(needed), "{needed:?} missing from {text:?}");
        }
        assert!(!text.contains("Time inputs are UTC"));
    }

    const GNSS_TOOLS: [&str; 5] = [
        "solve_rinex",
        "qc_log",
        "error_metrics",
        "inspect_file",
        "clean_track",
    ];
    const ASTRO_TOOLS: [&str; 1] = ["predict_passes"];
    const GNSS_NODES: [&str; 15] = [
        "Path",
        "ObservationFile",
        "BroadcastEphemeris",
        "Sp3",
        "Antex",
        "SolveInputs",
        "ReceiverSolution",
        "PositionErrorMetrics",
        "TrackPoint",
        "TrackFilter",
        "TrackRtsHistory",
        "FusionState",
        "RtkBaseline",
        "StaticReferenceSolution",
        "SsrCorrectionStore",
    ];
    const ASTRO_NODES: [&str; 7] = [
        "Path",
        "BroadcastEphemeris",
        "TleSet",
        "SsrCorrectionStore",
        "GroundStation",
        "PredictedPass",
        "PassPredictionOptions",
    ];
    const PROFILES: [Profile; 3] = [Profile::Gnss, Profile::Astro, Profile::All];

    fn rpc(graph: &CapabilityGraph, method: &str, params: Value) -> Value {
        serde_json::to_value(handle_request(request(method, params), graph)).unwrap()
    }

    fn expected_tools(profile: Profile) -> HashSet<&'static str> {
        match profile {
            Profile::Gnss => GNSS_TOOLS.into_iter().collect(),
            Profile::Astro => ASTRO_TOOLS.into_iter().collect(),
            Profile::All => GNSS_TOOLS.into_iter().chain(ASTRO_TOOLS).collect(),
        }
    }

    fn expected_nodes(profile: Profile) -> Vec<&'static str> {
        let all = CapabilityGraph::v1(Profile::All).nodes;
        let restricted: &[&str] = match profile {
            Profile::Gnss => &GNSS_NODES,
            Profile::Astro => &ASTRO_NODES,
            Profile::All => return all,
        };
        all.into_iter()
            .filter(|node| restricted.contains(node))
            .collect()
    }

    /// The full graph with every tool and edge at `function_path` removed, so
    /// its answers for that path are the answers for an unknown entry.
    fn graph_without(function_path: &str) -> CapabilityGraph {
        let mut graph = CapabilityGraph::v1(Profile::All);
        graph
            .tool_invocations
            .retain(|_, tool| tool.function_path != function_path);
        graph
            .edges
            .retain(|edge| edge.function_path != function_path);
        graph
    }

    fn assert_answers_as_unknown(graph: &CapabilityGraph, function_path: &str) {
        let unknown = graph_without(function_path);
        assert!(unknown.describe(function_path).is_none());
        for (method, params) in [
            (
                "capability/describe",
                json!({"function_path": function_path}),
            ),
            (
                "capability/invoke",
                json!({"function_path": function_path, "arguments": {}}),
            ),
            (
                "tools/call",
                json!({"name": function_path, "arguments": {}}),
            ),
        ] {
            assert_eq!(
                rpc(graph, method, params.clone()),
                rpc(&unknown, method, params),
                "{:?} {method} {function_path}",
                graph.profile
            );
        }
        assert_eq!(
            rpc(
                graph,
                "capability/describe",
                json!({"function_path": function_path})
            )["error"],
            json!({"code": -32601, "message": "unknown function path"})
        );
        assert_eq!(
            graph.entry_for_path(function_path),
            json!({"function_path": function_path, "status": "unregistered"})
        );
        assert_eq!(
            graph.entry_for_path(function_path),
            unknown.entry_for_path(function_path)
        );
    }

    #[test]
    fn profiles_list_and_call_only_their_tools() {
        let all_tools = expected_tools(Profile::All);
        for profile in PROFILES {
            let graph = CapabilityGraph::v1(profile);
            let expected = expected_tools(profile);
            let listed = rpc(&graph, "tools/list", json!({}));
            let names: HashSet<&str> = listed["result"]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .map(|tool| tool["name"].as_str().unwrap())
                .collect();
            assert_eq!(names, expected, "{profile:?}");

            for name in &all_tools {
                if expected.contains(name) {
                    // Dispatched: the missing arguments fail inside the tool.
                    let response =
                        rpc(&graph, "tools/call", json!({"name": name, "arguments": {}}));
                    assert!(response["error"].is_null(), "{profile:?} {name}");
                    assert_eq!(response["result"]["isError"], true);
                    let described = rpc(
                        &graph,
                        "capability/describe",
                        json!({"function_path": name}),
                    );
                    assert_eq!(described["result"]["tool"], *name);
                    let invoked = rpc(
                        &graph,
                        "capability/invoke",
                        json!({"function_path": name, "arguments": {}}),
                    );
                    assert_eq!(invoked["result"]["graph_entry"], described["result"]);
                } else {
                    assert_answers_as_unknown(&graph, name);
                }
            }
        }

        let gnss = CapabilityGraph::v1(Profile::Gnss);
        let response = rpc(
            &gnss,
            "capability/invoke",
            json!({"function_path": "error_metrics", "arguments": {
                "enu_covariance_3x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 4.0]],
            }}),
        );
        assert_eq!(response["result"]["status"], "ok");
        assert_eq!(response["result"]["result"]["validity_flag"], true);
    }

    #[test]
    fn profiles_show_edges_only_between_visible_nodes() {
        let full = CapabilityGraph::v1(Profile::All);
        for profile in PROFILES {
            let graph = CapabilityGraph::v1(profile);
            let nodes = expected_nodes(profile);
            let map = rpc(&graph, "capability/map", json!({}))["result"].clone();
            let listed_nodes: Vec<&str> = map["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|node| node["node"].as_str().unwrap())
                .collect();
            assert_eq!(listed_nodes, nodes, "{profile:?}");
            assert_eq!(
                nodes.contains(&"PassPredictionOptions"),
                profile != Profile::Gnss
            );
            assert_eq!(
                rpc(
                    &graph,
                    "resources/read",
                    json!({"uri": "sidereon://docs/capability-map"})
                )["result"],
                map
            );

            // Every edge whose endpoints are both visible, and no other.
            let expected_edges: Vec<Value> = full
                .edges
                .iter()
                .filter(|edge| nodes.contains(&edge.from) && nodes.contains(&edge.to))
                .map(edge_json)
                .collect();
            assert_eq!(map["edges"], json!(expected_edges), "{profile:?}");
            let tool_paths: HashSet<&str> = full
                .tool_invocations
                .values()
                .map(|tool| tool.function_path)
                .collect();
            for edge in &expected_edges {
                let path = edge["function_path"].as_str().unwrap();
                assert_eq!(edge["invokable"], false);
                assert!(!tool_paths.contains(path));
                let described = rpc(
                    &graph,
                    "capability/describe",
                    json!({"function_path": path}),
                );
                assert!(described["error"].is_null(), "{profile:?} {path}");
                let invoked = rpc(
                    &graph,
                    "capability/invoke",
                    json!({"function_path": path, "arguments": {}}),
                );
                assert_eq!(invoked["result"]["status"], "not invokable in v1");
                assert_eq!(invoked["result"]["graph_entry"], described["result"]);
                assert_eq!(graph.entry_for_path(path), described["result"]);
            }
            let visible_paths: HashSet<&str> = expected_edges
                .iter()
                .map(|edge| edge["function_path"].as_str().unwrap())
                .collect();
            for edge in &full.edges {
                if !visible_paths.contains(edge.function_path) {
                    assert_answers_as_unknown(&graph, edge.function_path);
                }
            }

            let matches = rpc(&graph, "capability/from_format", json!({"description": ""}));
            let all_matches: HashSet<String> =
                serde_json::from_value(matches["result"]["paths"].clone()).unwrap();
            assert_eq!(
                all_matches,
                visible_paths.iter().map(|path| path.to_string()).collect()
            );

            for node in &full.nodes {
                let response = rpc(&graph, "capability/operations_on", json!({"node": node}));
                let operations = &response["result"]["operations"];
                let expected: Vec<&Value> = expected_edges
                    .iter()
                    .filter(|edge| edge["from"] == *node || edge["to"] == *node)
                    .collect();
                assert_eq!(*operations, json!(expected), "{profile:?} {node}");

                for target in &full.nodes {
                    let path = rpc(
                        &graph,
                        "capability/path",
                        json!({"from": node, "to": target}),
                    )["result"]["path"]
                        .clone();
                    if !nodes.contains(node) || !nodes.contains(target) {
                        assert!(path.is_null(), "{profile:?} {node} -> {target}");
                        continue;
                    }
                    for step in path.as_array().into_iter().flatten() {
                        assert!(
                            visible_paths.contains(step.as_str().unwrap()),
                            "{profile:?} {node} -> {target} via {step}"
                        );
                    }
                }
            }
        }

        let path = |profile, from: &str, to: &str| {
            rpc(
                &CapabilityGraph::v1(profile),
                "capability/path",
                json!({"from": from, "to": to}),
            )["result"]["path"]
                .clone()
        };
        let spp = json!([
            "sidereon::spp_inputs_from_rinex_obs",
            "sidereon::solve_spp",
            "sidereon::metrics_from_position_covariance",
        ]);
        let pass = json!([
            "sidereon::astro::sgp4::parse_tle_file",
            "sidereon::passes::predict_passes",
        ]);
        assert_eq!(
            path(Profile::Gnss, "ObservationFile", "PositionErrorMetrics"),
            spp
        );
        assert_eq!(
            path(Profile::All, "ObservationFile", "PositionErrorMetrics"),
            spp
        );
        assert!(path(Profile::Astro, "ObservationFile", "PositionErrorMetrics").is_null());
        assert_eq!(path(Profile::Astro, "Path", "PredictedPass"), pass);
        assert_eq!(path(Profile::All, "Path", "PredictedPass"), pass);
        assert!(path(Profile::Gnss, "Path", "PredictedPass").is_null());
    }

    #[test]
    fn restricted_profiles_describe_other_profiles_as_unknown() {
        let gnss = CapabilityGraph::v1(Profile::Gnss);
        let astro = CapabilityGraph::v1(Profile::Astro);
        let all = CapabilityGraph::v1(Profile::All);

        for path in ["predict_passes", "sidereon::passes::predict_passes"] {
            assert_answers_as_unknown(&gnss, path);
            assert!(astro.describe(path).is_some());
            assert!(all.describe(path).is_some());
        }
        for path in ["clean_track", "sidereon::solve_spp"] {
            assert_answers_as_unknown(&astro, path);
            assert!(gnss.describe(path).is_some());
            assert!(all.describe(path).is_some());
        }
        assert_eq!(
            astro.describe("sidereon::passes::predict_passes"),
            Some(json!({
                "function_path": "sidereon::passes::predict_passes",
                "name": "predict_passes",
                "from": "TleSet",
                "to": "PredictedPass",
                "description": "Predict station pass windows from elements",
            }))
        );
        assert_eq!(
            gnss.describe("clean_track"),
            Some(json!({
                "tool": "clean_track",
                "schema": clean_track_schema(),
                "function_path": "clean_track",
            }))
        );
    }

    struct TrackFix {
        t_s: f64,
        position_m: [f64; 3],
        covariance_m2: [[f64; 3]; 3],
    }

    /// Fixes of a receiver moving at about 13 m/s, at uneven intervals.
    fn moving_fixes() -> Vec<TrackFix> {
        let times = [0.0, 1.0, 2.5, 4.0, 6.0, 7.0];
        let noise = [
            [0.3, -0.2, 0.5],
            [-0.4, 0.1, -0.3],
            [0.2, 0.6, 0.1],
            [-0.1, -0.5, 0.4],
            [0.5, 0.2, -0.6],
            [-0.3, 0.4, 0.2],
        ];
        times
            .into_iter()
            .zip(noise)
            .map(|(t_s, noise)| TrackFix {
                t_s,
                position_m: [
                    4_027_893.0 + 12.0 * t_s + noise[0],
                    307_045.0 - 5.0 * t_s + noise[1],
                    4_919_475.0 + 3.0 * t_s + noise[2],
                ],
                covariance_m2: [[4.0, 0.5, 0.0], [0.5, 9.0, -0.3], [0.0, -0.3, 16.0]],
            })
            .collect()
    }

    fn track_args(fixes: &[TrackFix], options: Value) -> Value {
        let mut args = options;
        args["points"] = fixes
            .iter()
            .map(|fix| {
                json!({
                    "t_s": fix.t_s,
                    "position_m": fix.position_m,
                    "covariance_m2": fix.covariance_m2,
                })
            })
            .collect();
        args
    }

    fn call_clean_track(arguments: Value) -> Value {
        let graph = CapabilityGraph::v1(Profile::Gnss);
        let response = rpc(
            &graph,
            "tools/call",
            json!({"name": "clean_track", "arguments": arguments}),
        );
        assert!(response["error"].is_null());
        response["result"].clone()
    }

    fn clean_track_output(arguments: Value) -> Value {
        let result = call_clean_track(arguments);
        assert_eq!(result["isError"], false, "{}", result["content"]);
        result["structuredContent"].clone()
    }

    fn clean_track_error(arguments: Value) -> String {
        let result = call_clean_track(arguments);
        assert_eq!(result["isError"], true);
        result["content"][0]["text"].as_str().unwrap().to_string()
    }

    type FilteredFix = (f64, [f64; 3]);
    type SmoothedFix = (f64, [f64; 3], [[f64; 3]; 3]);
    type CoreTrack = (Vec<FilteredFix>, Vec<SmoothedFix>);

    /// The track from the core filter and smoother called directly.
    fn core_track(fixes: &[TrackFix], initial_velocity_variance_m2_s2: f64) -> CoreTrack {
        let first = &fixes[0];
        let mut filter = TrackFilter::from_position3(
            TrackCoordinateFrame::Ecef,
            first.t_s,
            first.position_m,
            first.covariance_m2,
            initial_velocity_variance_m2_s2,
            1.0e-4,
        )
        .unwrap();
        assert_eq!(filter.state().velocity_m_s, vec![0.0; 3]);
        let mut history = TrackRtsHistoryBuilder::from_filter(&filter).unwrap();
        let mut filtered = vec![(first.t_s, first.position_m)];
        for fix in &fixes[1..] {
            filter
                .predict_recorded(fix.t_s - filter.state().t_s, &mut history)
                .unwrap();
            let rows: Vec<Vec<f64>> = fix.covariance_m2.iter().map(|row| row.to_vec()).collect();
            filter
                .update_position_recorded(&fix.position_m, &rows, &mut history)
                .unwrap();
            filtered.push((fix.t_s, filter.state().position3_m().unwrap()));
        }
        let smoothed = smooth_track_rts(&history.finish().unwrap())
            .unwrap()
            .epochs
            .into_iter()
            .map(|epoch| {
                (
                    epoch.t_s,
                    epoch.state.position3_m().unwrap(),
                    epoch.state.position_covariance3_m2().unwrap(),
                )
            })
            .collect();
        (filtered, smoothed)
    }

    fn bits(value: &Value) -> u64 {
        value.as_f64().unwrap().to_bits()
    }

    fn vector_bits(value: &Value) -> Vec<u64> {
        value.as_array().unwrap().iter().map(bits).collect()
    }

    fn assert_track_bits(output: &Value, expected: &CoreTrack) {
        let (filtered, smoothed) = expected;
        assert_eq!(output["filtered_count"], json!(filtered.len()));
        assert_eq!(output["smoothed_count"], json!(smoothed.len()));
        let out_filtered = output["filtered"].as_array().unwrap();
        let out_smoothed = output["smoothed"].as_array().unwrap();
        assert_eq!(out_filtered.len(), filtered.len());
        assert_eq!(out_smoothed.len(), smoothed.len());
        for (entry, (t_s, position_m)) in out_filtered.iter().zip(filtered) {
            assert_eq!(bits(&entry["t_s"]), t_s.to_bits());
            assert_eq!(
                vector_bits(&entry["position_m"]),
                position_m.map(f64::to_bits)
            );
        }
        for (entry, (t_s, position_m, covariance_m2)) in out_smoothed.iter().zip(smoothed) {
            assert_eq!(bits(&entry["t_s"]), t_s.to_bits());
            assert_eq!(
                vector_bits(&entry["position_m"]),
                position_m.map(f64::to_bits)
            );
            let rows = entry["position_covariance_m2"].as_array().unwrap();
            assert_eq!(rows.len(), 3);
            for (row, expected_row) in rows.iter().zip(covariance_m2) {
                assert_eq!(vector_bits(row), expected_row.map(f64::to_bits));
            }
        }
    }

    #[test]
    fn clean_track_forwards_the_initial_velocity_variance() {
        let fixes = moving_fixes();
        let default = core_track(&fixes, DEFAULT_INITIAL_VELOCITY_VARIANCE_M2_S2);
        let wide = core_track(&fixes, 400.0);

        // The variance matters on this track.
        let filtered_bits = |track: &CoreTrack| {
            track
                .0
                .iter()
                .map(|(_, position)| position.map(f64::to_bits))
                .collect::<Vec<_>>()
        };
        let smoothed_bits = |track: &CoreTrack| {
            track
                .1
                .iter()
                .map(|(_, position, _)| position.map(f64::to_bits))
                .collect::<Vec<_>>()
        };
        assert_ne!(filtered_bits(&default), filtered_bits(&wide));
        assert_ne!(smoothed_bits(&default), smoothed_bits(&wide));

        let omitted = clean_track_output(track_args(&fixes, json!({})));
        let explicit_new = clean_track_output(track_args(
            &fixes,
            json!({"initial_velocity_variance_m2_s2": 4.0}),
        ));
        let explicit_old =
            clean_track_output(track_args(&fixes, json!({"initial_velocity_m2_s": 4.0})));
        for output in [&omitted, &explicit_new, &explicit_old] {
            assert_track_bits(output, &default);
        }

        let wide_new = clean_track_output(track_args(
            &fixes,
            json!({"initial_velocity_variance_m2_s2": 400.0}),
        ));
        let wide_old =
            clean_track_output(track_args(&fixes, json!({"initial_velocity_m2_s": 400.0})));
        assert_track_bits(&wide_new, &wide);
        assert_track_bits(&wide_old, &wide);

        let explicit_acceleration = clean_track_output(track_args(
            &fixes,
            json!({
                "initial_velocity_variance_m2_s2": 400.0,
                "acceleration_variance_m2_s3": DEFAULT_ACCELERATION_VARIANCE_M2_S3,
            }),
        ));
        assert_track_bits(&explicit_acceleration, &wide);
    }

    #[test]
    fn clean_track_accepts_a_single_point() {
        let fixes = moving_fixes();
        let single = &fixes[..1];
        let output = clean_track_output(track_args(single, json!({})));
        assert_track_bits(&output, &core_track(single, 4.0));
        assert_eq!(output["filtered_count"], 1);
        assert_eq!(output["smoothed_count"], 1);
        assert_eq!(
            vector_bits(&output["filtered"][0]["position_m"]),
            single[0].position_m.map(f64::to_bits)
        );
        assert_eq!(
            vector_bits(&output["smoothed"][0]["position_m"]),
            single[0].position_m.map(f64::to_bits)
        );
    }

    #[test]
    fn clean_track_rejects_invalid_initialization() {
        let fixes = moving_fixes();
        let mut equal = moving_fixes();
        equal[2].t_s = equal[1].t_s;
        let mut decreasing = moving_fixes();
        decreasing[3].t_s = decreasing[2].t_s - 0.5;
        let both =
            "supply initial_velocity_variance_m2_s2 or its alias initial_velocity_m2_s, not both";
        for (arguments, message) in [
            (
                json!({"points": []}),
                "clean_track requires at least one point",
            ),
            (
                track_args(&equal, json!({})),
                "points must be strictly increasing in t_s",
            ),
            (
                track_args(&decreasing, json!({})),
                "points must be strictly increasing in t_s",
            ),
            (
                track_args(&fixes, json!({"initial_velocity_variance_m2_s2": -1.0})),
                "initial_velocity_variance_m2_s2 must be nonnegative",
            ),
            (
                track_args(&fixes, json!({"initial_velocity_m2_s": -1.0})),
                "initial_velocity_m2_s must be nonnegative",
            ),
            (
                track_args(&fixes, json!({"acceleration_variance_m2_s3": -1.0e-4})),
                "acceleration_variance_m2_s3 must be nonnegative",
            ),
            (
                track_args(
                    &fixes,
                    json!({"initial_velocity_variance_m2_s2": 4.0, "initial_velocity_m2_s": 4.0}),
                ),
                both,
            ),
            (
                track_args(
                    &fixes,
                    json!({"initial_velocity_variance_m2_s2": 1.0, "initial_velocity_m2_s": 9.0}),
                ),
                both,
            ),
        ] {
            assert_eq!(clean_track_error(arguments), message);
        }

        let zero = core_track(&fixes, 0.0);
        let output = clean_track_output(track_args(
            &fixes,
            json!({"initial_velocity_variance_m2_s2": 0.0, "acceleration_variance_m2_s3": 1.0e-4}),
        ));
        assert_track_bits(&output, &zero);
    }

    #[test]
    fn clean_track_schema_publishes_units_and_point_constraints() {
        let graph = CapabilityGraph::v1(Profile::Gnss);
        let listed = rpc(&graph, "tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == "clean_track")
            .unwrap()["inputSchema"]
            .clone();
        let described = rpc(
            &graph,
            "capability/describe",
            json!({"function_path": "clean_track"}),
        )["result"]["schema"]
            .clone();
        assert_eq!(listed, described);
        assert_eq!(listed, clean_track_schema());

        assert_eq!(listed["required"], json!(["points"]));
        assert_eq!(
            listed["not"],
            json!({"required": ["initial_velocity_variance_m2_s2", "initial_velocity_m2_s"]})
        );
        let points = &listed["properties"]["points"];
        assert_eq!(points["minItems"], 1);
        assert!(points["description"]
            .as_str()
            .unwrap()
            .contains("strictly increasing t_s order"));
        assert!(points["items"]["properties"]["t_s"]["description"]
            .as_str()
            .unwrap()
            .contains("strictly greater than the previous point's"));

        let variance = &listed["properties"]["initial_velocity_variance_m2_s2"];
        assert_eq!(variance["type"], "number");
        assert_eq!(variance["minimum"], 0.0);
        assert_eq!(variance["default"], 4.0);
        let text = variance["description"].as_str().unwrap();
        assert!(text.contains("Variance in m^2/s^2"));
        assert!(text.contains("starts at zero"));

        let alias = &listed["properties"]["initial_velocity_m2_s"];
        assert_eq!(alias["type"], "number");
        assert_eq!(alias["minimum"], 0.0);
        assert!(alias.get("default").is_none());
        let text = alias["description"].as_str().unwrap();
        assert!(text.contains("Alias of initial_velocity_variance_m2_s2"));
        assert!(text.contains("variance in m^2/s^2"));

        let acceleration = &listed["properties"]["acceleration_variance_m2_s3"];
        assert_eq!(acceleration["minimum"], 0.0);
        assert_eq!(acceleration["default"], 1.0e-4);
    }
}
