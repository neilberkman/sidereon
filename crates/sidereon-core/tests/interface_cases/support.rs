//! Reading of case files: inputs, options, times, results and refusals.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use sidereon_core::astro::time::{Instant, TimeScale};
use sidereon_core::GnssSatelliteId;

/// The results of a call, by the names `CALLS.md` gives them.
pub type Values = Map<String, Value>;
/// What one call gives.
pub type Outcome = Result<Values, Refusal>;

/// A refused call: one of the kinds of `CALLS.md`, and the input it names.
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal {
    pub kind: &'static str,
    pub field: Option<String>,
    pub text: String,
}

impl Refusal {
    pub fn new(kind: &'static str, text: impl std::fmt::Display) -> Self {
        Self {
            kind,
            field: None,
            text: text.to_string(),
        }
    }

    pub fn input(field: impl Into<String>, text: impl std::fmt::Display) -> Self {
        Self {
            kind: "invalid_input",
            field: Some(field.into()),
            text: text.to_string(),
        }
    }
}

/// The folder that holds the shared files.
pub fn interface_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("interface")
}

/// A 64-bit float as the case files write an expected one.
pub fn bits(value: f64) -> Value {
    Value::String(format!("f64:{:016x}", value.to_bits()))
}

/// Several 64-bit floats, in order.
pub fn all_bits(values: &[f64]) -> Value {
    values.iter().copied().map(bits).collect()
}

/// A 64-bit float, or `null` without one.
pub fn maybe_bits(value: Option<f64>) -> Value {
    value.map_or(Value::Null, bits)
}

/// The number a JSON value states: a decimal, or the bits of an `f64:` string.
pub fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => {
            let digits = text.strip_prefix("f64:")?;
            (digits.len() == 16).then_some(())?;
            u64::from_str_radix(digits, 16).ok().map(f64::from_bits)
        }
        _ => None,
    }
}

/// The satellite a token such as `G01` names.
pub fn satellite(token: &str) -> Result<GnssSatelliteId, Refusal> {
    token
        .parse()
        .map_err(|error| Refusal::input("satellite", format!("{token}: {error:?}")))
}

/// The time scale an abbreviation such as `GPST` names.
pub fn time_scale(label: &str) -> TimeScale {
    [
        TimeScale::Utc,
        TimeScale::Tai,
        TimeScale::Tt,
        TimeScale::Tcg,
        TimeScale::Tdb,
        TimeScale::Tcb,
        TimeScale::Gpst,
        TimeScale::Gst,
        TimeScale::Bdt,
        TimeScale::Glonasst,
        TimeScale::Qzsst,
    ]
    .into_iter()
    .find(|scale| scale.abbrev() == label)
    .unwrap_or_else(|| panic!("a case names the unknown time scale {label}"))
}

/// The members of one JSON object of a case. Every read is noted, so that a
/// member no call reads fails the case instead of being passed over.
pub struct Members<'a> {
    owner: String,
    map: Option<&'a Map<String, Value>>,
    read: RefCell<BTreeSet<String>>,
}

impl<'a> Members<'a> {
    pub fn new(owner: impl Into<String>, map: Option<&'a Map<String, Value>>) -> Self {
        Self {
            owner: owner.into(),
            map,
            read: RefCell::default(),
        }
    }

    /// The member, when it is stated.
    pub fn get(&self, name: &str) -> Option<&'a Value> {
        self.read.borrow_mut().insert(name.to_string());
        self.map?.get(name)
    }

    /// The member; without it the call is refused, naming it.
    pub fn need(&self, name: &str) -> Result<&'a Value, Refusal> {
        self.get(name)
            .ok_or_else(|| Refusal::input(name, format!("{name} is not stated")))
    }

    fn wrong(&self, name: &str, value: &Value) -> ! {
        panic!(
            "{}: {name} has a value of the wrong type: {value}",
            self.owner
        )
    }

    pub fn try_f64(&self, name: &str) -> Option<f64> {
        let value = self.get(name)?;
        Some(number(value).unwrap_or_else(|| self.wrong(name, value)))
    }

    pub fn f64(&self, name: &str) -> Result<f64, Refusal> {
        self.need(name)?;
        Ok(self.try_f64(name).expect("a stated member"))
    }

    pub fn try_i64(&self, name: &str) -> Option<i64> {
        let value = self.get(name)?;
        Some(value.as_i64().unwrap_or_else(|| self.wrong(name, value)))
    }

    pub fn i64(&self, name: &str) -> Result<i64, Refusal> {
        self.need(name)?;
        Ok(self.try_i64(name).expect("a stated member"))
    }

    pub fn try_usize(&self, name: &str) -> Option<usize> {
        self.try_i64(name)
            .map(|value| usize::try_from(value).expect("a count that is not negative"))
    }

    pub fn try_bool(&self, name: &str) -> Option<bool> {
        let value = self.get(name)?;
        Some(value.as_bool().unwrap_or_else(|| self.wrong(name, value)))
    }

    pub fn try_str(&self, name: &str) -> Option<&'a str> {
        let value = self.get(name)?;
        Some(value.as_str().unwrap_or_else(|| self.wrong(name, value)))
    }

    pub fn str(&self, name: &str) -> Result<&'a str, Refusal> {
        self.need(name)?;
        Ok(self.try_str(name).expect("a stated member"))
    }

    pub fn try_list(&self, name: &str) -> Option<&'a Vec<Value>> {
        let value = self.get(name)?;
        Some(value.as_array().unwrap_or_else(|| self.wrong(name, value)))
    }

    pub fn list(&self, name: &str) -> Result<&'a Vec<Value>, Refusal> {
        self.need(name)?;
        Ok(self.try_list(name).expect("a stated member"))
    }

    pub fn try_numbers(&self, name: &str) -> Option<Vec<f64>> {
        let list = self.try_list(name)?;
        Some(
            list.iter()
                .map(|value| number(value).unwrap_or_else(|| self.wrong(name, value)))
                .collect(),
        )
    }

    pub fn numbers(&self, name: &str) -> Result<Vec<f64>, Refusal> {
        self.need(name)?;
        Ok(self.try_numbers(name).expect("a stated member"))
    }

    pub fn try_array<const N: usize>(&self, name: &str) -> Option<[f64; N]> {
        self.try_numbers(name).map(|values| {
            values
                .try_into()
                .unwrap_or_else(|_| panic!("{}: {name} has {N} numbers", self.owner))
        })
    }

    pub fn array<const N: usize>(&self, name: &str) -> Result<[f64; N], Refusal> {
        self.need(name)?;
        Ok(self.try_array(name).expect("a stated member"))
    }

    pub fn try_object(&self, name: &str) -> Option<Members<'a>> {
        let value = self.get(name)?;
        let map = value.as_object().unwrap_or_else(|| self.wrong(name, value));
        Some(Members::new(format!("{}.{name}", self.owner), Some(map)))
    }

    pub fn satellite(&self, name: &str) -> Result<GnssSatelliteId, Refusal> {
        satellite(self.str(name)?)
    }

    /// The bytes of a file input.
    pub fn file(&self, name: &str) -> Result<Vec<u8>, Refusal> {
        file_bytes(self.need(name)?)
    }

    /// The text of a file input.
    pub fn text(&self, name: &str) -> Result<String, Refusal> {
        Ok(String::from_utf8(self.file(name)?).expect("a text file"))
    }

    /// An instant with its time scale.
    pub fn instant(&self, name: &str) -> Result<Instant, Refusal> {
        let value = self.need(name)?;
        let map = value.as_object().unwrap_or_else(|| self.wrong(name, value));
        let time = Members::new(format!("{}.{name}", self.owner), Some(map));
        let scale = time_scale(time.str("scale")?);
        let instant = if let Some(unix_us) = time.try_i64("unix_us") {
            Instant::from_unix_microseconds(scale, unix_us)
        } else {
            let civil = Civil::read(&time)?;
            Instant::from_calendar(
                scale,
                civil.year,
                civil.month,
                civil.day,
                civil.hour,
                civil.minute,
                civil.second,
            )
        };
        time.finish();
        instant.map_err(|error| Refusal::input(name, error))
    }

    /// Whole microseconds since 1970 of a time stated as `unix_us` in UTC.
    pub fn unix_us(&self, name: &str) -> Result<i64, Refusal> {
        let value = self.need(name)?;
        let map = value.as_object().unwrap_or_else(|| self.wrong(name, value));
        let time = Members::new(format!("{}.{name}", self.owner), Some(map));
        assert_eq!(time.str("scale")?, "UTC", "{}: {name}", self.owner);
        let unix_us = time.i64("unix_us")?;
        time.finish();
        Ok(unix_us)
    }

    /// Fails when a member is stated that no read asked for.
    pub fn finish(&self) {
        let read = self.read.borrow();
        for name in self.map.into_iter().flat_map(Map::keys) {
            assert!(
                read.contains(name),
                "{}: no such member in CALLS.md: {name}",
                self.owner
            );
        }
    }
}

/// Calendar fields without a time scale.
#[derive(Debug, Clone, Copy)]
pub struct Civil {
    pub year: i32,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: f64,
}

impl Civil {
    pub fn read(time: &Members<'_>) -> Result<Self, Refusal> {
        let fields: Vec<i64> = time
            .list("civil")?
            .iter()
            .map(|field| field.as_i64().expect("a whole calendar field"))
            .collect();
        let [year, month, day, hour, minute] = fields[..] else {
            panic!("civil has five fields");
        };
        Ok(Self {
            year: i32::try_from(year).expect("a year"),
            month: u8::try_from(month).expect("a month"),
            day: u8::try_from(day).expect("a day"),
            hour: u8::try_from(hour).expect("an hour"),
            minute: u8::try_from(minute).expect("a minute"),
            second: time.f64("second")?,
        })
    }
}

/// The bytes `{"file": "files/<name>"}` or `{"text": "<content>"}` states.
pub fn file_bytes(value: &Value) -> Result<Vec<u8>, Refusal> {
    let map = value.as_object().expect("a file input");
    assert_eq!(map.len(), 1, "a file input has one member: {value}");
    if let Some(text) = map.get("text") {
        return Ok(text.as_str().expect("a text").as_bytes().to_vec());
    }
    let name = map["file"].as_str().expect("a file name");
    assert!(name.starts_with("files/"), "{name} is not in files/");
    let path = interface_dir().join(name);
    Ok(std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display())))
}
