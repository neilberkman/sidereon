/* PROJ 9.3.0 vertical-grid shift oracle for orthometric -> ellipsoidal height.
 *
 * Usage:
 *   proj_vgrid --info
 *   proj_vgrid GTX_PATH H_ORTHO_M_HEX LAT_RAD_HEX LON_RAD_HEX
 *
 * `--info` prints `<proj_info().version>\t<dladdr libproj path>` so the driver
 * can verify the exact runtime PROJ version and loaded shared library.
 * Otherwise applies PROJ's forward `+proj=vgridshift` (`h = H + N`) to
 * `(lon_rad, lat_rad, H)` with networking disabled and prints the resulting
 * ellipsoidal height `h` as a hex float. Refuses any runtime PROJ version
 * other than 9.3.0.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <proj.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int find_libproj_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    if (!info->dlpi_name || !info->dlpi_name[0]) return 0;
    const char *base = strrchr(info->dlpi_name, '/');
    base = base ? base + 1 : info->dlpi_name;
    if (strncmp(base, "libproj", 7) == 0) {
        const char **out = (const char **)data;
        if (*out != NULL) {
            *out = "";
            return 1;
        }
        *out = info->dlpi_name;
    }
    return 0;
}

int main(int argc, char **argv) {
    PJ_INFO info = proj_info();
    if (argc == 2 && strcmp(argv[1], "--info") == 0) {
        const char *libproj_path = NULL;
        dl_iterate_phdr(find_libproj_cb, &libproj_path);
        if (!libproj_path || !libproj_path[0]) {
            fprintf(stderr, "expected exactly one loaded libproj library\n");
            return 1;
        }
        void *sym = dlsym(RTLD_NEXT, "proj_info");
        Dl_info dli;
        if (!sym || !dladdr(sym, &dli) || !dli.dli_fname ||
            strcmp(dli.dli_fname, libproj_path) != 0) {
            fprintf(stderr, "proj_info did not resolve to %s\n", libproj_path);
            return 1;
        }
        printf("%s\t%s\n", info.version ? info.version : "", libproj_path);
        return 0;
    }
    if (!info.version || strcmp(info.version, "9.3.0") != 0 ||
        info.major != 9 || info.minor != 3 || info.patch != 0) {
        fprintf(stderr, "PROJ 9.3.0 is required, found %s\n",
                info.version ? info.version : "(null)");
        return 1;
    }
    if (argc != 5) return 1;
    PJ_CONTEXT *ctx = proj_context_create();
    if (!ctx) return 1;
    proj_context_set_enable_network(ctx, 0);
    char spec[4096];
    snprintf(spec, sizeof(spec), "+proj=pipeline +step +proj=vgridshift +grids=%s +multiplier=1", argv[1]);
    PJ *P = proj_create(ctx, spec);
    if (!P) {
        fprintf(stderr, "proj_create failed: %s\n", proj_errno_string(proj_context_errno(ctx)));
        proj_context_destroy(ctx);
        return 1;
    }
    double h_ortho = strtod(argv[2], NULL);
    double lat_rad = strtod(argv[3], NULL);
    double lon_rad = strtod(argv[4], NULL);
    PJ_COORD in = proj_coord(lon_rad, lat_rad, h_ortho, 0.0);
    PJ_COORD out = proj_trans(P, PJ_FWD, in);
    int err = proj_errno(P);
    proj_destroy(P);
    proj_context_destroy(ctx);
    if (err != 0) {
        fprintf(stderr, "proj_trans failed: %s\n", proj_errno_string(err));
        return 1;
    }
    printf("%a\n", out.lpz.z);
    return 0;
}
