from typing_extensions import TypeAlias
from typing import Final

State: TypeAlias = int
Action: TypeAlias = int
Observation: TypeAlias = int
Information: TypeAlias = int

NoState: Final = -1
NoAction: Final = -1
NoObservation: Final = -1
NoInformation: Final = -1
