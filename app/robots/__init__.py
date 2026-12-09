from typing import Annotated

from .robot_00_query import EnhancementRunner as QueryRobot
from .robot_00_query import EnhancementRunnerMode
from .robot_00_query_set import EnhancementRunner as QuerySetRobot
from .robot_01_prefilter import EnhancementRunner as PrefilterRobot
from .robot_02_llm import EnhancementRunner as LLMRobot

type Robot = Annotated[
    type[QueryRobot | QuerySetRobot | PrefilterRobot | LLMRobot],
    "Any concrete EnhancementRunner subclass in this package",
]
__all__ = [
    "EnhancementRunnerMode",
    "LLMRobot",
    "PrefilterRobot",
    "QueryRobot",
    "QuerySetRobot",
    "Robot",
]
