/* Bit-exact oracle for the quantities of the eclipse-season search from
 * Orekit 13.1.10: the beta angle of BetaAngleDetector.calculateBetaAngle and
 * the switching functions of the two EclipseDetector instances
 * SolarRadiationPressure builds (penumbra with margin +1e-10 rad, umbra with
 * margin -1e-10 rad), for a spherical Earth of 6371 km and for the same
 * equatorial radius with the WGS84 flattening.
 *
 * The states are points of five orbits (low, GPS, GLONASS, geostationary and
 * eccentric) in GCRF. For each state the Sun is placed at a set of separation
 * angles from the direction of the Earth's centre, toward the orbit normal
 * and toward the along-track direction, so that the cases cover sunlight,
 * penumbra and umbra. Every coordinate and value is recorded as raw IEEE 754
 * binary64 hex bits.
 *
 * usage: java EclipseSeasonOracle <orekit-data directory> <orekit-data commit>
 */

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;

import org.hipparchus.CalculusFieldElement;
import org.hipparchus.geometry.euclidean.threed.FieldVector3D;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.util.FastMath;
import org.orekit.bodies.OneAxisEllipsoid;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.frames.Frame;
import org.orekit.frames.FramesFactory;
import org.orekit.orbits.KeplerianOrbit;
import org.orekit.orbits.PositionAngleType;
import org.orekit.propagation.SpacecraftState;
import org.orekit.propagation.events.BetaAngleDetector;
import org.orekit.propagation.events.EclipseDetector;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.FieldAbsoluteDate;
import org.orekit.utils.AbsolutePVCoordinates;
import org.orekit.utils.Constants;
import org.orekit.utils.ExtendedPositionProvider;
import org.orekit.utils.PVCoordinates;

public final class EclipseSeasonOracle {

    private static final double EARTH_RADIUS = 6371000.0;
    private static final double WGS84_FLATTENING = 1.0 / 298.257223563;
    private static final double ANGULAR_MARGIN = 1.0e-10;
    private static final double MU = 3.986004418e14;
    private static final double AU = 1.495978707e11;

    private static Frame gcrf;

    private EclipseSeasonOracle() {
    }

    private static final class FixedBody implements ExtendedPositionProvider {

        private final Vector3D position;

        FixedBody(final Vector3D position) {
            this.position = position;
        }

        @Override
        public Vector3D getPosition(final AbsoluteDate date, final Frame frame) {
            if (frame == gcrf) {
                return position;
            }
            return gcrf.getStaticTransformTo(frame, date).transformPosition(position);
        }

        @Override
        public <T extends CalculusFieldElement<T>> FieldVector3D<T> getPosition(
                final FieldAbsoluteDate<T> date, final Frame frame) {
            final FieldVector3D<T> p = new FieldVector3D<>(date.getField(), position);
            if (frame == gcrf) {
                return p;
            }
            return gcrf.getStaticTransformTo(frame, date).transformPosition(p);
        }
    }

    public static void main(final String[] args) throws IOException {
        if (args.length != 2) {
            throw new IllegalArgumentException(
                "usage: EclipseSeasonOracle <orekit-data directory> <orekit-data commit>");
        }
        DataContext.getDefault().getDataProvidersManager()
            .addProvider(new DirectoryCrawler(new File(args[0])));
        gcrf = FramesFactory.getGCRF();
        final AbsoluteDate date = AbsoluteDate.J2000_EPOCH;

        // name, semi-major axis (m), eccentricity, inclination, argument of
        // perigee and right ascension of the node (deg)
        final Object[][] orbits = {
            {"low", 6798.0e3, 0.0005, 51.6, 30.0, 250.0},
            {"gps", 26560.0e3, 0.005, 55.0, 200.0, 30.0},
            {"glonass", 25508.0e3, 0.0005, 64.8, 10.0, 140.0},
            {"geostationary", 42164.17e3, 0.0002, 0.05, 0.0, 80.0},
            {"eccentric", 20000.0e3, 0.6, 40.0, 100.0, 30.0},
        };
        final double[] anomalies = {0.3, 1.9, 3.4, 5.1};
        final double[] separations = {
            0.001, 0.05, 0.12, 0.145, 0.15, 0.16, 0.23, 0.245, 0.26, 0.6,
            1.15, 1.215, 1.24, 1.6, 2.4, 3.1,
        };

        final OneAxisEllipsoid sphere = new OneAxisEllipsoid(EARTH_RADIUS, 0.0, gcrf);
        final OneAxisEllipsoid oblate = new OneAxisEllipsoid(EARTH_RADIUS, WGS84_FLATTENING, gcrf);

        final List<String> cases = new ArrayList<>();
        for (final Object[] orbit : orbits) {
            for (int k = 0; k < anomalies.length; ++k) {
                final KeplerianOrbit kepler = new KeplerianOrbit(
                    (Double) orbit[1], (Double) orbit[2],
                    FastMath.toRadians((Double) orbit[3]),
                    FastMath.toRadians((Double) orbit[4]),
                    FastMath.toRadians((Double) orbit[5]),
                    anomalies[k], PositionAngleType.TRUE, gcrf, date, MU);
                final PVCoordinates pv = kepler.getPVCoordinates();
                final Vector3D p = pv.getPosition();
                final Vector3D v = pv.getVelocity();
                final SpacecraftState state =
                    new SpacecraftState(new AbsolutePVCoordinates(gcrf, date, new PVCoordinates(p, v)));
                final Vector3D radial = p.normalize();
                final Vector3D normal = Vector3D.crossProduct(p, v).normalize();
                final Vector3D along = Vector3D.crossProduct(normal, radial);
                for (int j = 0; j < separations.length; ++j) {
                    for (int side = 0; side < 2; ++side) {
                        final Vector3D across = side == 0 ? normal : along;
                        final double distance = AU * ((j + side) % 2 == 0 ? 0.983 : 1.017);
                        final Vector3D sun = new Vector3D(
                            1.0, p,
                            -distance * FastMath.cos(separations[j]), radial,
                            distance * FastMath.sin(separations[j]), across);
                        final FixedBody body = new FixedBody(sun);
                        final double beta = BetaAngleDetector.calculateBetaAngle(state, body, gcrf);
                        final StringBuilder line = new StringBuilder();
                        line.append("{\"name\": \"").append(orbit[0]).append('_').append(k)
                            .append('_').append(j).append(side == 0 ? "_normal" : "_along").append("\"");
                        line.append(", \"position_m_bits\": ").append(hexVec3(p));
                        line.append(", \"velocity_m_s_bits\": ").append(hexVec3(v));
                        line.append(", \"sun_m_bits\": ").append(hexVec3(sun));
                        line.append(", \"beta_bits\": ").append(hex(beta));
                        line.append(", \"spherical\": ").append(switching(state, body, sphere));
                        line.append(", \"wgs84\": ").append(switching(state, body, oblate));
                        line.append("}");
                        cases.add(line.toString());
                    }
                }
            }
        }

        final StringBuilder out = new StringBuilder();
        out.append("{\n");
        out.append("  \"_source\": {\n");
        out.append("    \"generator\": \"fixtures-generators/orekit_eclipse_season_oracle/generate.sh\",\n");
        out.append("    \"orekit\": \"").append(mavenVersion("org.orekit", "orekit")).append("\",\n");
        out.append("    \"hipparchus\": \"").append(mavenVersion("org.hipparchus", "hipparchus-core")).append("\",\n");
        out.append("    \"orekit_data_commit\": \"").append(args[1]).append("\",\n");
        out.append("    \"java\": \"").append(System.getProperty("java.runtime.version")).append("\"\n");
        out.append("  },\n");
        out.append("  \"sun_radius_m_bits\": ").append(hex(Constants.SUN_RADIUS)).append(",\n");
        out.append("  \"earth_radius_m_bits\": ").append(hex(EARTH_RADIUS)).append(",\n");
        out.append("  \"wgs84_flattening_bits\": ").append(hex(WGS84_FLATTENING)).append(",\n");
        out.append("  \"angular_margin_bits\": ").append(hex(ANGULAR_MARGIN)).append(",\n");
        out.append("  \"cases\": [\n");
        for (int i = 0; i < cases.size(); ++i) {
            out.append("    ").append(cases.get(i)).append(i + 1 < cases.size() ? ",\n" : "\n");
        }
        out.append("  ]\n}\n");
        System.out.print(out);
    }

    /** The switching functions of SolarRadiationPressure's two eclipse detectors. */
    private static String switching(final SpacecraftState state, final FixedBody sun,
                                    final OneAxisEllipsoid earth) {
        final double penumbra = new EclipseDetector(sun, Constants.SUN_RADIUS, earth)
            .withPenumbra().withMargin(ANGULAR_MARGIN).g(state);
        final double umbra = new EclipseDetector(sun, Constants.SUN_RADIUS, earth)
            .withUmbra().withMargin(-ANGULAR_MARGIN).g(state);
        return "{\"penumbra_bits\": " + hex(penumbra) + ", \"umbra_bits\": " + hex(umbra) + "}";
    }

    private static String mavenVersion(final String group, final String artifact) throws IOException {
        final String resource = "/META-INF/maven/" + group + "/" + artifact + "/pom.properties";
        try (InputStream in = EclipseSeasonOracle.class.getResourceAsStream(resource)) {
            if (in == null) {
                throw new IllegalStateException("no " + resource + " on the class path");
            }
            final Properties properties = new Properties();
            properties.load(in);
            return properties.getProperty("version");
        }
    }

    private static String hex(final double v) {
        return String.format("\"0x%016x\"", Double.doubleToRawLongBits(v));
    }

    private static String hexVec3(final Vector3D v) {
        return "[" + hex(v.getX()) + ", " + hex(v.getY()) + ", " + hex(v.getZ()) + "]";
    }
}
