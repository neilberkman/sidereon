# Public inputs the RTKLIB rows download on the build host. Source after setting
# CACHE. Every download and every decompressed file is checked against the
# SHA-256 recorded here.
#
# WTZR00DEU (Wettzell) 2020 day 177 (2020-06-25), the day of the repository's
# RINEX fixtures: the IGS daily 30 s mixed observation file (Hatanaka compressed)
# and the station's mixed navigation file, from the IGS archive at BKG.
# RNXCMP is the Hatanaka (de)compression tool of the Geospatial Information
# Authority of Japan, used to expand the observation file.

IGS_DAY_URL="https://igs.bkg.bund.de/root_ftp/IGS/obs/2020/177"
WTZR_OBS_NAME="WTZR00DEU_R_20201770000_01D_30S_MO"
WTZR_NAV_NAME="WTZR00DEU_R_20201770000_01D_MN"
WTZR_OBS_GZ_SHA256="12782a8f3ffe0e25c986df544436b93ec0cc6be6134f08b9a371818bc7b1760c"
WTZR_NAV_GZ_SHA256="d62fed1a520e1b6b5ec8657e684c26a9d89809c20e79ab1f1eac02da14498698"
WTZR_OBS_SHA256="938c9b442d3f60e93858c862f4702aca7ceb8f44a995a68b400fceba903c8555"
WTZR_NAV_SHA256="6022e5510d87bcc329b928af2ad6687508856214b5a8fb0624db4ed0cbf7ef7e"
RNXCMP_URL="https://terras.gsi.go.jp/ja/crx2rnx/RNXCMP_4.2.0_src.tar.gz"
RNXCMP_SHA256="9a452d2908a27c5b3152cc424e048847221c065e97f6b1f1a585c7b0c34fbace"

# check_sha256 <file> <digest>
check_sha256() {
    local actual
    actual="$(sha256sum "$1" | awk '{print $1}')"
    if [[ "$actual" != "$2" ]]; then
        echo "$1: SHA-256 $actual, expected $2" >&2
        return 1
    fi
}

# fetch_verified <url> <file> <digest>
fetch_verified() {
    if [[ ! -f "$2" ]]; then
        curl -sS -f --retry 3 --max-time 900 -o "$2.part" "$1"
        mv -f "$2.part" "$2"
    fi
    check_sha256 "$2" "$3"
}

# Download, expand and check the WTZR navigation file; set WTZR_NAV.
wtzr_nav_file() {
    local dir="$CACHE/data"
    mkdir -p "$dir"
    fetch_verified "$IGS_DAY_URL/$WTZR_NAV_NAME.rnx.gz" "$dir/$WTZR_NAV_NAME.rnx.gz" \
        "$WTZR_NAV_GZ_SHA256"
    WTZR_NAV="$dir/$WTZR_NAV_NAME.rnx"
    if [[ ! -f "$WTZR_NAV" ]]; then
        gzip -dc "$dir/$WTZR_NAV_NAME.rnx.gz" > "$WTZR_NAV.part"
        mv -f "$WTZR_NAV.part" "$WTZR_NAV"
    fi
    check_sha256 "$WTZR_NAV" "$WTZR_NAV_SHA256"
}

# Download, expand and check the WTZR day; set WTZR_OBS and WTZR_NAV.
wtzr_day_files() {
    local dir="$CACHE/data"
    mkdir -p "$dir"
    wtzr_nav_file
    fetch_verified "$RNXCMP_URL" "$dir/RNXCMP_4.2.0_src.tar.gz" "$RNXCMP_SHA256"
    if [[ ! -x "$dir/crx2rnx" ]]; then
        tar -xzf "$dir/RNXCMP_4.2.0_src.tar.gz" -C "$dir"
        cc -O2 -o "$dir/crx2rnx" "$dir/RNXCMP_4.2.0_src/source/crx2rnx.c"
    fi
    fetch_verified "$IGS_DAY_URL/$WTZR_OBS_NAME.crx.gz" "$dir/$WTZR_OBS_NAME.crx.gz" \
        "$WTZR_OBS_GZ_SHA256"
    WTZR_OBS="$dir/$WTZR_OBS_NAME.rnx"
    if [[ ! -f "$WTZR_OBS" ]]; then
        gzip -dc "$dir/$WTZR_OBS_NAME.crx.gz" | "$dir/crx2rnx" - > "$WTZR_OBS.part"
        mv -f "$WTZR_OBS.part" "$WTZR_OBS"
    fi
    check_sha256 "$WTZR_OBS" "$WTZR_OBS_SHA256"
}

# The input description the results record.
wtzr_inputs_json() {
    printf '{"observation":{"source":"%s","sha256_compressed":"%s","path":"%s.rnx","sha256":"%s",' \
        "$IGS_DAY_URL/$WTZR_OBS_NAME.crx.gz" "$WTZR_OBS_GZ_SHA256" "$WTZR_OBS_NAME" "$WTZR_OBS_SHA256"
    printf '"expanded_with":"RNXCMP 4.2.0 crx2rnx (%s, SHA-256 %s)"},' "$RNXCMP_URL" "$RNXCMP_SHA256"
    printf '"navigation":{"source":"%s","sha256_compressed":"%s","path":"%s.rnx","sha256":"%s"}}\n' \
        "$IGS_DAY_URL/$WTZR_NAV_NAME.rnx.gz" "$WTZR_NAV_GZ_SHA256" "$WTZR_NAV_NAME" "$WTZR_NAV_SHA256"
}
