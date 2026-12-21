import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import org.orekit.gnss.metric.messages.ParsedMessage;
import org.orekit.gnss.metric.messages.common.PhaseBias;
import org.orekit.gnss.metric.messages.ssr.igm.SsrIgm06;
import org.orekit.gnss.metric.messages.ssr.igm.SsrIgm06Data;
import org.orekit.gnss.metric.messages.ssr.igm.SsrIgm06Header;
import org.orekit.gnss.metric.messages.ssr.subtype.SsrIm201;
import org.orekit.gnss.metric.messages.ssr.subtype.SsrIm201Data;
import org.orekit.gnss.metric.messages.ssr.subtype.SsrIm201Header;
import org.orekit.gnss.metric.parser.ByteArrayEncodedMessage;
import org.orekit.gnss.metric.parser.IgsSsrMessagesParser;

/**
 * Orekit 13.1.10 IGS SSR 4076 decoding oracle for VTEC IM201 and SBAS
 * phase-bias IM126 (which RTKLIB demo5 does not decode).
 */
public final class Oracle {
    private static String hexBits(double v) {
        return String.format("%016x", Double.doubleToRawLongBits(v));
    }

    private static List<byte[]> extractFrames(byte[] stream, List<Integer> offsets) {
        List<byte[]> bodies = new ArrayList<>();
        int pos = 0;
        while (pos + 6 <= stream.length) {
            if ((stream[pos] & 0xFF) != 0xD3) {
                pos++;
                continue;
            }
            int len = ((stream[pos + 1] & 0x03) << 8) | (stream[pos + 2] & 0xFF);
            if (pos + 3 + len + 3 > stream.length) {
                break;
            }
            offsets.add(pos);
            bodies.add(Arrays.copyOfRange(stream, pos + 3, pos + 3 + len));
            pos += 3 + len + 3;
        }
        return bodies;
    }

    private static int readSubtype(byte[] body) {
        if (body.length < 3) {
            return -1;
        }
        int msgNum = ((body[0] & 0xFF) << 4) | ((body[1] & 0xFF) >> 4);
        if (msgNum != 4076) {
            return -1;
        }
        // 12 bits msgNum + 3 bits version + 8 bits subtype = bits 15..22
        return ((body[1] & 0x01) << 7) | ((body[2] & 0xFE) >> 1);
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            System.err.println("usage: Oracle <im201|sbas126> <stream.rtcm3>");
            System.exit(2);
        }
        String mode = args[0];
        byte[] stream = Files.readAllBytes(Paths.get(args[1]));
        List<Integer> offsets = new ArrayList<>();
        List<byte[]> bodies = extractFrames(stream, offsets);

        if ("im201".equals(mode)) {
            IgsSsrMessagesParser parser = new IgsSsrMessagesParser(
                Collections.singletonList(201), null);
            for (int i = 0; i < bodies.size(); i++) {
                byte[] body = bodies.get(i);
                if (readSubtype(body) != 201) {
                    continue;
                }
                ByteArrayEncodedMessage enc = new ByteArrayEncodedMessage(body);
                enc.start();
                ParsedMessage pm = parser.parse(enc, false);
                SsrIm201 msg = (SsrIm201) pm;
                SsrIm201Header h = msg.getHeader();
                StringBuilder sb = new StringBuilder();
                sb.append("{\"offset\":").append(offsets.get(i))
                  .append(",\"subtype\":201")
                  .append(",\"epoch_s_bits\":\"").append(hexBits(h.getSsrEpoch1s())).append("\"")
                  .append(",\"udi\":").append(h.getSsrUpdateInterval())
                  .append(",\"mmi\":").append(h.getSsrMultipleMessageIndicator())
                  .append(",\"iod_ssr\":").append(h.getIodSsr())
                  .append(",\"provider_id\":").append(h.getSsrProviderId())
                  .append(",\"solution_id\":").append(h.getSsrSolutionId())
                  .append(",\"quality_bits\":\"").append(hexBits(h.getVtecQualityIndicator())).append("\"")
                  .append(",\"layer_count\":").append(h.getNumberOfIonosphericLayers())
                  .append(",\"layers\":[");
                List<SsrIm201Data> layers = msg.getData();
                for (int li = 0; li < layers.size(); li++) {
                    if (li > 0) sb.append(",");
                    SsrIm201Data d = layers.get(li);
                    int deg = d.getSphericalHarmonicsDegree();
                    int ord = d.getSphericalHarmonicsOrder();
                    double[][] cnm = d.getCnm();
                    double[][] snm = d.getSnm();
                    sb.append("{\"height_m_bits\":\"").append(hexBits(d.getHeightIonosphericLayer())).append("\"")
                      .append(",\"degree\":").append(deg)
                      .append(",\"order\":").append(ord)
                      .append(",\"cosine_bits\":[");
                    boolean first = true;
                    for (int m = 0; m <= ord; m++) {
                        for (int n = m; n <= deg; n++) {
                            if (!first) sb.append(",");
                            first = false;
                            sb.append("\"").append(hexBits(cnm[n][m])).append("\"");
                        }
                    }
                    sb.append("],\"sine_bits\":[");
                    first = true;
                    for (int m = 1; m <= ord; m++) {
                        for (int n = m; n <= deg; n++) {
                            if (!first) sb.append(",");
                            first = false;
                            sb.append("\"").append(hexBits(snm[n][m])).append("\"");
                        }
                    }
                    sb.append("]}");
                }
                sb.append("]}");
                System.out.println(sb);
            }
        } else if ("sbas126".equals(mode)) {
            IgsSsrMessagesParser parser = new IgsSsrMessagesParser(
                Collections.singletonList(126), null);
            for (int i = 0; i < bodies.size(); i++) {
                byte[] body = bodies.get(i);
                if (readSubtype(body) != 126) {
                    continue;
                }
                ByteArrayEncodedMessage enc = new ByteArrayEncodedMessage(body);
                enc.start();
                ParsedMessage pm = parser.parse(enc, false);
                SsrIgm06 msg = (SsrIgm06) pm;
                SsrIgm06Header h = msg.getHeader();
                StringBuilder sb = new StringBuilder();
                sb.append("{\"offset\":").append(offsets.get(i))
                  .append(",\"subtype\":126")
                  .append(",\"epoch_s_bits\":\"").append(hexBits(h.getSsrEpoch1s())).append("\"")
                  .append(",\"udi\":").append(h.getSsrUpdateInterval())
                  .append(",\"mmi\":").append(h.getSsrMultipleMessageIndicator())
                  .append(",\"iod_ssr\":").append(h.getIodSsr())
                  .append(",\"provider_id\":").append(h.getSsrProviderId())
                  .append(",\"solution_id\":").append(h.getSsrSolutionId())
                  .append(",\"disp_cons\":").append(h.isConsistencyMaintained())
                  .append(",\"mw_cons\":").append(h.isMelbourneWubbenaConsistencyMaintained())
                  .append(",\"records\":[");
                List<SsrIgm06Data> recs = new ArrayList<>();
                for (List<SsrIgm06Data> list : msg.getSsrIgm06Data().values()) {
                    recs.addAll(list);
                }
                recs.sort((a, b) -> Integer.compare(a.getSatelliteID(), b.getSatelliteID()));
                for (int ri = 0; ri < recs.size(); ri++) {
                    if (ri > 0) sb.append(",");
                    SsrIgm06Data r = recs.get(ri);
                    sb.append("{\"sat_id\":").append(r.getSatelliteID())
                      .append(",\"yaw_bits\":\"").append(hexBits(r.getYawAngle())).append("\"")
                      .append(",\"yaw_rate_bits\":\"").append(hexBits(r.getYawRate())).append("\"")
                      .append(",\"biases\":[");
                    Map<Integer, PhaseBias> sorted = new TreeMap<>(r.getPhaseBiases());
                    boolean first = true;
                    for (PhaseBias pb : sorted.values()) {
                        if (!first) sb.append(",");
                        first = false;
                        sb.append("{\"sig\":").append(pb.getSignalID())
                          .append(",\"int_ind\":").append(pb.isSignalInteger())
                          .append(",\"wl_ind\":").append(pb.getSignalWideLaneIntegerIndicator())
                          .append(",\"disc\":").append(pb.getDiscontinuityCounter())
                          .append(",\"bias_bits\":\"").append(hexBits(pb.getPhaseBias())).append("\"}");
                    }
                    sb.append("]}");
                }
                sb.append("]}");
                System.out.println(sb);
            }
        } else {
            System.err.println("unknown mode: " + mode);
            System.exit(2);
        }
    }
}
