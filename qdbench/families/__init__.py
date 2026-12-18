from .oscillator import BreathingTrap, PiecewiseTrap
from .planar import LorentzSinusoid, LorentzSteps, MaxwellSteps

FAMILIES = {f.name: f for f in (LorentzSteps(), LorentzSinusoid(), MaxwellSteps(),
                                 BreathingTrap(), PiecewiseTrap())}

__all__ = ["FAMILIES"]
