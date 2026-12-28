#!/usr/bin/env python3
"""Write the made-up code bias files of tests/fixtures/bias.

Every number is a formula of the satellite, the signal and the station. Nothing is an
estimate of a real bias.

    python3 made_up.py ../../tests/fixtures/bias
"""

import sys
from pathlib import Path

GPS = [f"G{prn:02d}" for prn in range(1, 33)]
GLONASS = [f"R{slot:02d}" for slot in range(1, 25)]
GALILEO = [f"E{prn:02d}" for prn in range(1, 37)]
SIGNALS = {
    "G": ["C1C", "C1W", "C2L", "C2W", "C2X"],
    "R": ["C1C", "C1P", "C2C", "C2P"],
    "E": ["C1C", "C1X", "C5Q", "C5X"],
}
STATIONS = [("ALGO", "40104M002"), ("MADE", "00001M001"), ("UPPP", "00002M001")]


def made_up(seed, scale, limit):
    """A whole number of 1 / scale in [-limit, limit], never zero."""
    span = 2 * limit * scale
    value = (seed * 7919 + 104729) % span - limit * scale
    return (value or 1) / scale


def line(text):
    return f"{text:<80}\n".encode("latin-1")


def bias_sinex():
    rows = []
    for system, satellites in (("G", GPS), ("R", GLONASS), ("E", GALILEO)):
        for satellite in satellites:
            number = int(satellite[1:])
            for index, signal in enumerate(SIGNALS[system]):
                seed = ord(system) * 10007 + number * 131 + index * 17
                sigma = 0.0010 + (seed % 90) / 10000
                rows.append(
                    f" OSB  {system}{900 + number:03d} {satellite}           {signal:<4}      "
                    f"2026:152:00000 2026:182:00000 ns   {made_up(seed, 10000, 15):21.4f} {sigma:11.4f}\n"
                )
    rule = "*" + "-" * 79 + "\n"
    out = [
        f"%=BIA 1.00 TST 2026:182:31588 TST 2026:152:00000 2026:182:00000 A {len(rows):08d}\n".encode(),
        rule.encode(),
        b"* Made-up numbers in the format Bias-SINEX 1.00\n",
        rule.encode(),
        line("+FILE/REFERENCE"),
        line("*INFO_TYPE_________ INFO" + "_" * 56),
        line(" DESCRIPTION        Sidereon test data"),
        line(" OUTPUT             Made-up code biases of G/R/E satellites"),
        line("-FILE/REFERENCE"),
        rule.encode(),
        line("+FILE/COMMENT"),
        line(" Every bias of this file is a made-up number."),
        # The byte 0xE4 alone is not UTF-8.
        line(" The word M\u00e4rz holds a Latin-1 letter."),
        line("-FILE/COMMENT"),
        rule.encode(),
        line("+INPUT/ACKNOWLEDGMENTS"),
        line("*AGENCY DESCRIPTION" + "_" * 60),
        line(" TST Sidereon test data"),
        line("-INPUT/ACKNOWLEDGMENTS"),
        rule.encode(),
        b"+BIAS/DESCRIPTION\n",
        b"*KEYWORD________________________________ VALUE(S)_______________________________\n",
        b" OBSERVATION_SAMPLING                             300\n",
        b" PARAMETER_SPACING                              86400\n",
        b" DETERMINATION_METHOD                    COMBINED_ANALYSIS\n",
        b" BIAS_MODE                               ABSOLUTE\n",
        b" TIME_SYSTEM                             G\n",
        b" SATELLITE_CLOCK_REFERENCE_OBSERVABLES   G  C1W  C2W\n",
        b" SATELLITE_CLOCK_REFERENCE_OBSERVABLES   R  C1P  C2P\n",
        b" SATELLITE_CLOCK_REFERENCE_OBSERVABLES   E  C1C  C5Q\n",
        b"-BIAS/DESCRIPTION\n",
        rule.encode(),
        b"+BIAS/SOLUTION\n",
        b"*BIAS SVN_ PRN STATION__ OBS1 OBS2 BIAS_START____ BIAS_END______ UNIT "
        b"__ESTIMATED_VALUE____ _STD_DEV___\n",
    ]
    out += [row.encode() for row in rows]
    out += [b"-BIAS/SOLUTION\n", b"%=ENDBIA\n"]
    return b"".join(out)


def code_dcb():
    # G34 and R28 are above the numbers in use, and G33 is left out between them.
    satellites = GPS + ["G34"] + GLONASS + ["R27", "R28"]
    rows = []
    for satellite in satellites:
        seed = ord(satellite[0]) * 10007 + int(satellite[1:]) * 137
        rows.append((satellite, seed))
    for index, (station, domes) in enumerate(STATIONS):
        for system in "GR":
            seed = ord(system) * 10007 + 100003 + index * 139
            rows.append((f"{system}     {station} {domes}", seed))
    text = (
        "CODE'S MONTHLY GNSS P1-C1 DCB SOLUTION, YEAR 2026, MONTH 06      01-JUL-26 00:00\n"
        + "-" * 80
        + "\n\nDIFFERENTIAL (P1-C1) CODE BIASES FOR SATELLITES AND RECEIVERS:\n\n"
        "PRN / STATION NAME        VALUE (NS)  RMS (NS)\n"
        "***   ****************    *****.***   *****.***\n"
    )
    for name, seed in rows:
        text += f"{name:<22}{made_up(seed, 1000, 3):13.3f}{(seed % 40 + 1) / 1000:12.3f}\n"
    return text.encode()


def main():
    folder = Path(sys.argv[1])
    (folder / "made_up_osb_202606.bia").write_bytes(bias_sinex())
    (folder / "made_up_p1c1_202606.dcb").write_bytes(code_dcb())


if __name__ == "__main__":
    main()
