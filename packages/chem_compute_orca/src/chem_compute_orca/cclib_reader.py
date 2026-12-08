"""Small ORCA 6.1 LEAN-SCF bridge to cclib's scientific reader.

cclib 1.8.1 recognizes the older SCF ITERATIONS banner. ORCA 6.1.1
prints ORCA LEAN-SCF instead, so its final convergence reader encounters
an absent SCF group. Start that group from the printed banner; cclib
continues to read the actual final energies and convergence quantities.
Intermediate SCF iteration curves are not synthesized.
"""

import re

from cclib.parser import ORCA


def reader_text(text: str) -> str:
    """Terminate the orbital table before ORCA 6.1's explanatory footnote.

    The original output remains untouched. No printed orbital is removed;
    this footnote is not an orbital record and cclib 1.8.1 tries to parse it.
    """
    text = re.sub(
        r"(?m)^[ \t]*\*Only the first \d+ virtual orbitals were printed\.[ \t]*$", "", text
    )
    # cclib uses this legacy label only as the enthalpy-section sentinel;
    # the following printed enthalpy is the quantity it reads and exports.
    text = re.sub(r"(?m)^Total thermal energy(?=[ \t]+\.\.\.)", "Total free energy", text)
    # ORCA 6.1 inserts density/method metadata before the Cartesian dipole
    # table. cclib expects the XYZ header immediately after the underline.
    return re.sub(
        r"(?m)(^DIPOLE MOMENT\r?\n-+\r?\n)(?:[^\n]*\n){0,12}"
        r"(?=[ \t]+X[ \t]+Y[ \t]+Z[ \t]*\r?$)",
        r"\1",
        text,
    )


class Orca611Reader(ORCA):
    def extract(self, inputfile, line):
        if line.strip() == "ORCA LEAN-SCF":
            if not hasattr(self, "scfvalues"):
                self.scfvalues = []
            self.scfvalues.append([])
        super().extract(inputfile, line)
