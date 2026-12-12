"""Periodic (physical layer, pass) calendars in execution order."""


def loopmoe(layers, passes):
    if layers < 1 or passes < 1:
        raise ValueError("Expected positive layer and pass counts")
    return [(layer, phase) for phase in range(passes) for layer in range(layers)]


VISITS = ([(layer, 0) for layer in range(6)]
          + [(6 + layer, phase) for layer, phase in loopmoe(12, 3)]
          + [(layer, 0) for layer in range(18, 24)])
SCHEDULE = tuple(layer for layer, _ in VISITS)


def bank_capacities(c, two_bank=False):
    """Inkling has 20 NVFP4 layers and four MXFP8 layers."""
    if c < 1:
        raise ValueError("Expected positive capacity")
    return (20 * c, 4 * c) if two_bank else (24 * c,)
