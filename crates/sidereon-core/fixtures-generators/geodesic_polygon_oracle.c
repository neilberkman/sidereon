#include "geodesic.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct ellipsoid_spec {
    const char *name;
    double a;
    double f;
};

struct vertex {
    double lat;
    double lon;
};

static void print_bits(const double values[], size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint64_t bits;
        memcpy(&bits, &values[i], sizeof bits);
        printf(" %016" PRIx64, bits);
    }
}

static void emit_direct(const char *ellps, const struct geod_geodesic *g, const char *name,
                        double lat1, double lon1, double azi1, double s12) {
    double lat2, lon2, azi2, dist, reduced, m12, m21, area;
    const double arc = geod_gendirect(g, lat1, lon1, azi1, GEOD_NOFLAGS, s12,
                                      &lat2, &lon2, &azi2, &dist, &reduced, &m12, &m21, &area);
    const double args[] = {lat1, lon1, azi1, s12};
    const double out[] = {lat2, lon2, azi2, dist, arc, reduced, m12, m21};
    printf("ED %s %s", ellps, name);
    print_bits(args, 4);
    print_bits(out, 8);
    putchar('\n');
}

static void emit_inverse(const char *ellps, const struct geod_geodesic *g, const char *name,
                         double lat1, double lon1, double lat2, double lon2) {
    double dist, azi1, azi2, reduced, m12, m21, area;
    const double arc = geod_geninverse(g, lat1, lon1, lat2, lon2,
                                       &dist, &azi1, &azi2, &reduced, &m12, &m21, &area);
    const double args[] = {lat1, lon1, lat2, lon2};
    const double out[] = {dist, azi1, azi2, arc, reduced, m12, m21};
    printf("EI %s %s", ellps, name);
    print_bits(args, 4);
    print_bits(out, 7);
    putchar('\n');
}

static void emit_poly_case(const char *ellps, const struct geod_geodesic *g, const char *name,
                           const struct vertex *pts, size_t n, int all_modes) {
    struct geod_polygon p;
    geod_polygon_init(&p, 0);
    for (size_t i = 0; i < n; ++i) {
        geod_polygon_addpoint(g, &p, pts[i].lat, pts[i].lon);
    }
    for (int rev = 0; rev <= (all_modes ? 1 : 0); ++rev) {
        for (int sgn = 1; sgn >= (all_modes ? 0 : 1); --sgn) {
            double area = 0.0, perim = 0.0;
            unsigned count = geod_polygon_compute(g, &p, rev, sgn, &area, &perim);
            const double out[] = {perim, area};
            printf("POLY %s %s %d %d %u", ellps, name, rev, sgn, count);
            print_bits(out, 2);
            putchar('\n');
        }
    }
}

static void emit_line_case(const char *ellps, const struct geod_geodesic *g, const char *name,
                           const struct vertex *pts, size_t n) {
    struct geod_polygon p;
    geod_polygon_init(&p, 1);
    for (size_t i = 0; i < n; ++i) {
        geod_polygon_addpoint(g, &p, pts[i].lat, pts[i].lon);
    }
    double perim = 0.0;
    unsigned count = geod_polygon_compute(g, &p, 0, 1, NULL, &perim);
    printf("LINE %s %s %u", ellps, name, count);
    print_bits(&perim, 1);
    putchar('\n');
}

static void emit_incremental_cases(const struct geod_geodesic *g) {
    /* 1. Polygon built with addpoint + addedge (including prime-meridian wrap and negative edge) */
    {
        struct geod_polygon p;
        double area = 0.0, perim = 0.0;
        geod_polygon_init(&p, 0);
        geod_polygon_addpoint(g, &p, 40.64, -73.78);
        geod_polygon_addedge(g, &p, 50.0, 6000000.0);
        geod_polygon_addedge(g, &p, 120.0, 5000000.0);
        geod_polygon_addedge(g, &p, 210.0, -500000.0);
        geod_polygon_addedge(g, &p, -100.0, 4500000.0);
        for (int rev = 0; rev <= 1; ++rev) {
            for (int sgn = 1; sgn >= 0; --sgn) {
                unsigned count = geod_polygon_compute(g, &p, rev, sgn, &area, &perim);
                const double out[] = {perim, area, p.lat, p.lon};
                printf("INC addedge-poly %d %d %u", rev, sgn, count);
                print_bits(out, 4);
                putchar('\n');
            }
        }
        /* testpoint on that polygon */
        for (int rev = 0; rev <= 1; ++rev) {
            for (int sgn = 1; sgn >= 0; --sgn) {
                unsigned count = geod_polygon_testpoint(g, &p, 25.0, -40.0, rev, sgn, &area, &perim);
                const double out[] = {perim, area};
                printf("INC testpoint-poly %d %d %u", rev, sgn, count);
                print_bits(out, 2);
                putchar('\n');
            }
        }
        /* testedge on that polygon (positive and negative distance) */
        for (int rev = 0; rev <= 1; ++rev) {
            for (int sgn = 1; sgn >= 0; --sgn) {
                unsigned count = geod_polygon_testedge(g, &p, 75.0, 2500000.0, rev, sgn, &area, &perim);
                const double out[] = {perim, area};
                printf("INC testedge-pos %d %d %u", rev, sgn, count);
                print_bits(out, 2);
                putchar('\n');
            }
        }
        unsigned count = geod_polygon_testedge(g, &p, 75.0, -1200000.0, 0, 1, &area, &perim);
        const double out_neg[] = {perim, area};
        printf("INC testedge-neg 0 1 %u", count);
        print_bits(out_neg, 2);
        putchar('\n');
    }

    /* 2. Addedges wrapping past 360 deg longitude (long unroll transitdirect check) */
    {
        struct geod_polygon p;
        double area = 0.0, perim = 0.0;
        geod_polygon_init(&p, 0);
        geod_polygon_addpoint(g, &p, 70.0, -10.0);
        geod_polygon_addedge(g, &p, 85.0, 8000000.0);
        geod_polygon_addedge(g, &p, 95.0, 8000000.0);
        unsigned count = geod_polygon_compute(g, &p, 0, 1, &area, &perim);
        const double out[] = {perim, area, p.lat, p.lon};
        printf("INC addedge-long-unroll 0 1 %u", count);
        print_bits(out, 4);
        putchar('\n');
    }

    /* 3. Mixed addpoint + addedge + addpoint */
    {
        struct geod_polygon p;
        double area = 0.0, perim = 0.0;
        geod_polygon_init(&p, 0);
        geod_polygon_addpoint(g, &p, 10.0, 175.0);
        geod_polygon_addedge(g, &p, 90.0, 1000000.0);
        geod_polygon_addpoint(g, &p, 20.0, -175.0);
        geod_polygon_addpoint(g, &p, 20.0, 175.0);
        unsigned count = geod_polygon_compute(g, &p, 0, 1, &area, &perim);
        const double out[] = {perim, area, p.lat, p.lon};
        printf("INC mixed-antimeridian 0 1 %u", count);
        print_bits(out, 4);
        putchar('\n');
    }

    /* 4. Polyline addedge, testpoint, testedge */
    {
        struct geod_polygon p;
        double perim = 0.0;
        geod_polygon_init(&p, 1);
        geod_polygon_addpoint(g, &p, 40.64, -73.78);
        geod_polygon_addedge(g, &p, 50.0, 6000000.0);
        geod_polygon_addedge(g, &p, 120.0, 5000000.0);
        unsigned count = geod_polygon_compute(g, &p, 0, 1, NULL, &perim);
        const double out1[] = {perim, p.lat, p.lon};
        printf("INCLINE addedge-line %u", count);
        print_bits(out1, 3);
        putchar('\n');

        count = geod_polygon_testpoint(g, &p, 25.0, -40.0, 0, 1, NULL, &perim);
        printf("INCLINE testpoint-line %u", count);
        print_bits(&perim, 1);
        putchar('\n');

        count = geod_polygon_testedge(g, &p, 75.0, 2500000.0, 0, 1, NULL, &perim);
        printf("INCLINE testedge-line %u", count);
        print_bits(&perim, 1);
        putchar('\n');
    }

    /* 5. testpoint on empty and 1-vertex polygon, testedge on 1-vertex polygon */
    {
        struct geod_polygon p;
        double area = 0.0, perim = 0.0;
        geod_polygon_init(&p, 0);
        unsigned count = geod_polygon_testpoint(g, &p, 10.0, 20.0, 0, 1, &area, &perim);
        const double out0[] = {perim, area};
        printf("INC testpoint-empty 0 1 %u", count);
        print_bits(out0, 2);
        putchar('\n');

        geod_polygon_addpoint(g, &p, 10.0, 20.0);
        count = geod_polygon_testpoint(g, &p, 11.0, 21.0, 0, 1, &area, &perim);
        const double out1[] = {perim, area};
        printf("INC testpoint-one 0 1 %u", count);
        print_bits(out1, 2);
        putchar('\n');

        count = geod_polygon_testedge(g, &p, 45.0, 100000.0, 0, 1, &area, &perim);
        const double out2[] = {perim, area};
        printf("INC testedge-one 0 1 %u", count);
        print_bits(out2, 2);
        putchar('\n');
    }
}

int main(void) {
    const struct ellipsoid_spec ellipsoids[] = {
        {"wgs84", 6378137.0, 1.0 / 298.257223563},
        {"grs80", 6378137.0, 1.0 / 298.257222101},
        {"sphere", 6371000.0, 0.0},
        {"oblate-50", 6378137.0, 1.0 / 50.0},
        {"prolate-100", 6378137.0, -1.0 / 100.0},
        {"mars", 3396190.0, 1.0 / 169.8944472236118},
    };

    const struct vertex octant_ccw[] = {{0, 0}, {0, 90}, {90, 0}};
    const struct vertex octant_cw[] = {{0, 0}, {90, 0}, {0, 90}};
    const struct vertex antarctica[] = {
        {-72.9, -74}, {-71.9, -102}, {-74.9, -102}, {-74.3, -131}, {-77.5, -163},
        {-77.4, 163}, {-71.7, 172}, {-65.9, 140}, {-65.7, 113}, {-66.6, 88},
        {-66.9, 59}, {-69.8, 25}, {-70.0, -4}, {-71.0, -14}, {-77.3, -33},
        {-77.9, -46}, {-74.7, -61},
    };
    const struct vertex antarctica_cw[] = {
        {-74.7, -61}, {-77.9, -46}, {-77.3, -33}, {-71.0, -14}, {-70.0, -4},
        {-69.8, 25}, {-66.9, 59}, {-66.6, 88}, {-65.7, 113}, {-65.9, 140},
        {-71.7, 172}, {-77.4, 163}, {-77.5, -163}, {-74.3, -131}, {-74.9, -102},
        {-71.9, -102}, {-72.9, -74},
    };
    const struct vertex arctic_ccw[] = {{80, 0}, {80, 90}, {80, 180}, {80, -90}};
    const struct vertex arctic_cw[] = {{80, 0}, {80, -90}, {80, 180}, {80, 90}};
    const struct vertex antimeridian_ccw[] = {{10, 179}, {10, -179}, {12, -179}, {12, 179}};
    const struct vertex antimeridian_cw[] = {{10, 179}, {12, 179}, {12, -179}, {10, -179}};
    const struct vertex antimeridian_unwrapped[] = {{10, 179}, {10, 181}, {12, 181}, {12, 179}};
    const struct vertex prime_meridian[] = {{48, -2}, {48, 2}, {52, 2}, {52, -2}};
    const struct vertex prime_vertex_zero[] = {{10, -1}, {10, 0}, {11, 1}, {11, -1}};
    const struct vertex repeated[] = {{0, 0}, {0, 0}, {0, 90}, {90, 0}, {90, 0}};
    const struct vertex explicitly_closed[] = {{0, 0}, {0, 90}, {90, 0}, {0, 0}};
    const struct vertex degen_one[] = {{45, 10}};
    const struct vertex degen_two[] = {{45, 10}, {46, 11}};
    const struct vertex all_identical[] = {{45, 10}, {45, 10}, {45, 10}};
    /* ~5m x 5m small polygons at equator, mid-latitude, and high latitude */
    const struct vertex small_5m_equator[] = {
        {0.0, 0.0}, {0.0, 4.5e-5}, {4.5e-5, 4.5e-5}, {4.5e-5, 0.0},
    };
    const struct vertex small_5m_midlat[] = {
        {45.0, 10.0}, {45.0, 10.000063}, {45.000045, 10.000063}, {45.000045, 10.0},
    };
    const struct vertex small_5m_highlat[] = {
        {80.0, 20.0}, {80.0, 20.00026}, {80.000045, 20.00026}, {80.000045, 20.0},
    };
    const struct vertex small_1m[] = {
        {60.0, 11.0}, {60.0, 11.000018}, {60.000009, 11.000018}, {60.000009, 11.0},
    };
    /* Large polygons (> half the ellipsoid, and exact hemisphere) */
    const struct vertex large_over_half[] = {{-10, 0}, {-10, 90}, {-10, 180}, {-10, -90}};
    const struct vertex large_complement_small[] = {{10, 10}, {11, 10}, {10, 11}};
    const struct vertex hemisphere_eq[] = {{0, 0}, {0, 90}, {0, 180}, {0, -90}};
    /* Self-intersecting rings: symmetric bowtie and asymmetric figure-8 */
    const struct vertex bowtie_sym[] = {{-1, -1}, {1, 1}, {-1, 1}, {1, -1}};
    const struct vertex figure8_asym[] = {
        {0, 0}, {0, 2}, {2, 2}, {0, 0}, {0, -1}, {1, -1},
    };
    /* Exterior + holes rings */
    const struct vertex hole_ext[] = {{40, -5}, {40, 5}, {50, 5}, {50, -5}};
    const struct vertex hole_in_cw[] = {{42, -2}, {45, -2}, {45, 2}, {42, 2}};
    const struct vertex hole_in_ccw[] = {{42, -2}, {42, 2}, {45, 2}, {45, -2}};
    const struct vertex hole_in2_cw[] = {{46, 0}, {48, 0}, {48, 3}, {46, 3}};

    for (size_t e = 0; e < sizeof ellipsoids / sizeof ellipsoids[0]; ++e) {
        struct geod_geodesic g;
        geod_init(&g, ellipsoids[e].a, ellipsoids[e].f);
        const char *ename = ellipsoids[e].name;

        /* Direct and inverse checks on every non-WGS84 ellipsoid */
        if (e > 0) {
            emit_direct(ename, &g, "jfk", 40.64, -73.78, 45.0, 10000000.0);
            emit_direct(ename, &g, "equator", 0.0, 179.0, 90.0, 400000.0);
            emit_inverse(ename, &g, "jfk-sin", 40.64, -73.78, 1.36, 103.99);
            emit_inverse(ename, &g, "antipodal", 30.0, 0.0, -29.99, 179.9);
            emit_inverse(ename, &g, "short", 45.0, 10.0, 45.00001, 10.00001);
            emit_inverse(ename, &g, "equator", 0.0, 0.0, 0.0, 179.5);
        }

        /* Octant and Antarctica on every ellipsoid */
        emit_poly_case(ename, &g, "octant-ccw", octant_ccw, 3, e == 0);
        emit_poly_case(ename, &g, "octant-cw", octant_cw, 3, e == 0);
        emit_poly_case(ename, &g, "antarctica", antarctica, 17, e == 0);
        emit_poly_case(ename, &g, "large-over-half", large_over_half, 4, 1);
        emit_line_case(ename, &g, "octant-line", octant_ccw, 3);
    }

    /* Full WGS84 polygon and polyline suite */
    struct geod_geodesic wgs84;
    geod_init(&wgs84, 6378137.0, 1.0 / 298.257223563);
    emit_poly_case("wgs84", &wgs84, "antarctica-cw", antarctica_cw, 17, 1);
    emit_poly_case("wgs84", &wgs84, "arctic-ccw", arctic_ccw, 4, 1);
    emit_poly_case("wgs84", &wgs84, "arctic-cw", arctic_cw, 4, 1);
    emit_poly_case("wgs84", &wgs84, "antimeridian-ccw", antimeridian_ccw, 4, 1);
    emit_poly_case("wgs84", &wgs84, "antimeridian-cw", antimeridian_cw, 4, 1);
    emit_poly_case("wgs84", &wgs84, "antimeridian-unwrapped", antimeridian_unwrapped, 4, 0);
    emit_poly_case("wgs84", &wgs84, "prime-meridian", prime_meridian, 4, 0);
    emit_poly_case("wgs84", &wgs84, "prime-vertex-zero", prime_vertex_zero, 4, 0);
    emit_poly_case("wgs84", &wgs84, "repeated", repeated, 5, 0);
    emit_poly_case("wgs84", &wgs84, "explicitly-closed", explicitly_closed, 4, 0);
    emit_poly_case("wgs84", &wgs84, "degen-0", NULL, 0, 0);
    emit_poly_case("wgs84", &wgs84, "degen-1", degen_one, 1, 0);
    emit_poly_case("wgs84", &wgs84, "degen-2", degen_two, 2, 0);
    emit_poly_case("wgs84", &wgs84, "all-identical", all_identical, 3, 0);
    emit_poly_case("wgs84", &wgs84, "small-5m-equator", small_5m_equator, 4, 0);
    emit_poly_case("wgs84", &wgs84, "small-5m-midlat", small_5m_midlat, 4, 0);
    emit_poly_case("wgs84", &wgs84, "small-5m-highlat", small_5m_highlat, 4, 0);
    emit_poly_case("wgs84", &wgs84, "small-1m", small_1m, 4, 0);
    emit_poly_case("wgs84", &wgs84, "large-complement-small", large_complement_small, 3, 1);
    emit_poly_case("wgs84", &wgs84, "hemisphere-eq", hemisphere_eq, 4, 1);
    emit_poly_case("wgs84", &wgs84, "bowtie-sym", bowtie_sym, 4, 0);
    emit_poly_case("wgs84", &wgs84, "figure8-asym", figure8_asym, 6, 0);
    emit_poly_case("wgs84", &wgs84, "hole-ext", hole_ext, 4, 0);
    emit_poly_case("wgs84", &wgs84, "hole-in-cw", hole_in_cw, 4, 0);
    emit_poly_case("wgs84", &wgs84, "hole-in-ccw", hole_in_ccw, 4, 0);
    emit_poly_case("wgs84", &wgs84, "hole-in2-cw", hole_in2_cw, 4, 0);

    emit_line_case("wgs84", &wgs84, "antarctica-line", antarctica, 17);
    emit_line_case("wgs84", &wgs84, "antimeridian-line", antimeridian_ccw, 4);
    emit_line_case("wgs84", &wgs84, "repeated-line", repeated, 5);
    emit_line_case("wgs84", &wgs84, "degen-0-line", NULL, 0);
    emit_line_case("wgs84", &wgs84, "degen-1-line", degen_one, 1);

    emit_incremental_cases(&wgs84);

    return ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
