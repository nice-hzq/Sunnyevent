# gait_models.py - 数据模型定义
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any
from dataclasses import dataclass, field
from typing import List
from dataclasses import dataclass
from typing import Optional


@dataclass
class CadenceData:
    left: float = 0.0
    right: float = 0.0


@dataclass
class WalkingSpeedData:
    left: float = 0.0
    right: float = 0.0


@dataclass
class StrideTimeData:
    left: float = 0.0
    right: float = 0.0


@dataclass
class StepLengthData:
    left: float = 0.0
    right: float = 0.0


@dataclass
class StepTimeData:
    left: float = 0.0
    right: float = 0.0


@dataclass
class ValidStepsData:
    left: int = 0
    right: int = 0


@dataclass
class SupportPhaseData:
    left: float = 0.0
    right: float = 0.0


@dataclass
class SwingPhaseData:
    left: float = 0.0
    right: float = 0.0


@dataclass
class InitialContact:
    left: float = 0.0
    right: float = 0.0


@dataclass
class ToeOff:
    left: float = 0.0
    right: float = 0.0


@dataclass
class LateralBending:
    left: float = 0.0
    right: float = 0.0


@dataclass
class AnteriorPosteriorTilt:
    left: float = 0.0
    right: float = 0.0


@dataclass
class Rotation:
    left: float = 0.0
    right: float = 0.0


@dataclass
class TrunkPelvisAngle:
    angle: float = 0.0


@dataclass
class SwingVelocityForward:
    left: float = 0.0
    right: float = 0.0


@dataclass
class SwingVelocityBackward:
    left: float = 0.0
    right: float = 0.0


@dataclass
class RangeOfMotion:
    left: float = 0.0
    right: float = 0.0


@dataclass
class ArmHipAngle:
    angle: float = 0.0


@dataclass
class ShankImpact:
    left: float = 0.0
    right: float = 0.0


@dataclass
class FootImpact:
    left: float = 0.0
    right: float = 0.0


@dataclass
class ProgressionAngle:
    left: float = 0.0
    right: float = 0.0


@dataclass
class JointValuePair:
    left: float = 0.0
    right: float = 0.0


@dataclass
# class JointExtremes:
#     hipFlexionMax: JointValuePair = None          # 髋屈曲最大
#     hipExtensionMax: JointValuePair = None        # 髋伸展最大
#     kneeFlexionMax: JointValuePair = None         # 膝屈曲最大
#     kneeExtensionMax: JointValuePair = None       # 膝伸展最大
#
#     def __post_init__(self):
#         if self.hipFlexionMax is None:
#             self.hipFlexionMax = JointValuePair()
#         if self.hipExtensionMax is None:
#             self.hipExtensionMax = JointValuePair()
#         if self.kneeFlexionMax is None:
#             self.kneeFlexionMax = JointValuePair()
#         if self.kneeExtensionMax is None:
#             self.kneeExtensionMax = JointValuePair()

@dataclass
class JointValuePair:
    def __init__(self, left=None, right=None):
        self.left = left
        self.right = right


class HipFlexionMax(JointValuePair):
    pass


class HipExtensionMax(JointValuePair):
    pass


class KneeFlexionMax(JointValuePair):
    pass


class KneeExtensionMax(JointValuePair):
    pass


class AnkleFlexionMax(JointValuePair):
    pass


class AnkleExtensionMax(JointValuePair):
    pass

    def __repr__(self):
        return f"left: {self.left}, right: {self.right}"


# 定义 JointExtremes 类，包含每个关节的最大屈曲和伸展角度
@dataclass
class JointExtremes:
    hipFlexionMax: JointValuePair = None  # 髋屈曲最大
    hipExtensionMax: JointValuePair = None  # 髋伸展最大
    kneeFlexionMax: JointValuePair = None  # 膝屈曲最大
    kneeExtensionMax: JointValuePair = None  # 膝伸展最大
    ankleFlexionMax: JointValuePair = None  # 踝屈曲最大
    ankleExtensionMax: JointValuePair = None  # 踝伸展最大

    def __post_init__(self):
        # 初始化 JointValuePair，如果字段没有被赋值
        if self.hipFlexionMax is None:
            self.hipFlexionMax = JointValuePair()
        if self.hipExtensionMax is None:
            self.hipExtensionMax = JointValuePair()
        if self.kneeFlexionMax is None:
            self.kneeFlexionMax = JointValuePair()
        if self.kneeExtensionMax is None:
            self.kneeExtensionMax = JointValuePair()
        if self.ankleFlexionMax is None:
            self.ankleFlexionMax = JointValuePair()
        if self.ankleExtensionMax is None:
            self.ankleExtensionMax = JointValuePair()


@dataclass
class BasicParameters:
    turnSteps: int = 0
    turnDuration: float = 0.0
    stepWidth: float = 0.0
    cadence: CadenceData = None
    gaitCycle: float = 0.0
    walkingSpeed: WalkingSpeedData = None
    walkingDistance: float = 0.0
    totalSteps: int = 0
    strideTime: StrideTimeData = None

    def __post_init__(self):
        if self.cadence is None:
            self.cadence = CadenceData()
        if self.walkingSpeed is None:
            self.walkingSpeed = WalkingSpeedData()
        if self.strideTime is None:
            self.strideTime = StrideTimeData()


@dataclass
class StepParameters:
    stepLength: StepLengthData = None
    stepLengthDeviation: float = 0.0
    strideLength: float = 0.0
    stepTime: StepTimeData = None
    validSteps: ValidStepsData = None
    footLiftHeight: StepLengthData = None

    def __post_init__(self):
        if self.stepLength is None:
            self.stepLength = StepLengthData()
        if self.stepTime is None:
            self.stepTime = StepTimeData()
        if self.validSteps is None:
            self.validSteps = ValidStepsData()
        if self.footLiftHeight is None:
            self.footLiftHeight = StepLengthData()


@dataclass
class PhaseParameters:
    doubleSupportPhase: float = 0.0
    supportPhase: SupportPhaseData = None
    swingPhase: SwingPhaseData = None
    initialContact: InitialContact = None
    toeOff: ToeOff = None

    def __post_init__(self):
        if self.supportPhase is None:
            self.supportPhase = SupportPhaseData()
        if self.swingPhase is None:
            self.swingPhase = SwingPhaseData()
        if self.initialContact is None:
            self.initialContact = InitialContact()
        if self.toeOff is None:
            self.toeOff = ToeOff()


@dataclass
class TrunkParameters:
    lateralBending: LateralBending = None
    anteriorPosteriorTilt: AnteriorPosteriorTilt = None
    rotation: Rotation = None
    trunkPelvisAngle: float = 0.0

    def __post_init__(self):
        if self.lateralBending is None:
            self.lateralBending = LateralBending()
        if self.anteriorPosteriorTilt is None:
            self.anteriorPosteriorTilt = AnteriorPosteriorTilt()
        if self.rotation is None:
            self.rotation = Rotation()


@dataclass
class ArmParameters:
    swingVelocityForward: SwingVelocityForward = None
    swingVelocityBackward: SwingVelocityBackward = None
    rangeOfMotion: RangeOfMotion = None
    armHipAngle: float = 0.0

    def __post_init__(self):
        if self.swingVelocityForward is None:
            self.swingVelocityForward = SwingVelocityForward()
        if self.swingVelocityBackward is None:
            self.swingVelocityBackward = SwingVelocityBackward()
        if self.rangeOfMotion is None:
            self.rangeOfMotion = RangeOfMotion()


@dataclass
class ImpactParameters:
    shankImpact: ShankImpact = None
    footImpact: FootImpact = None

    def __post_init__(self):
        if self.shankImpact is None:
            self.shankImpact = ShankImpact()
        if self.footImpact is None:
            self.footImpact = FootImpact()


@dataclass
class FootParameters:
    progressionAngle: ProgressionAngle = None

    def __post_init__(self):
        if self.progressionAngle is None:
            self.progressionAngle = ProgressionAngle()


@dataclass
class GaitAnalysisResult:
    version: str = "1.0"
    timestamp: int = 0
    sessionDuration: float = 0.0

    basicParameters: BasicParameters = None
    stepParameters: StepParameters = None
    phaseParameters: PhaseParameters = None
    trunkParameters: TrunkParameters = None
    armParameters: ArmParameters = None
    impactParameters: ImpactParameters = None
    footParameters: FootParameters = None

    # === 🔵 新增：关节最大值参数 ===
    jointExtremes: JointExtremes = None

    def __post_init__(self):
        if self.basicParameters is None:
            self.basicParameters = BasicParameters()
        if self.stepParameters is None:
            self.stepParameters = StepParameters()
        if self.phaseParameters is None:
            self.phaseParameters = PhaseParameters()
        if self.trunkParameters is None:
            self.trunkParameters = TrunkParameters()
        if self.armParameters is None:
            self.armParameters = ArmParameters()
        if self.impactParameters is None:
            self.impactParameters = ImpactParameters()
        if self.footParameters is None:
            self.footParameters = FootParameters()

        # 🔵 初始化 jointExtremes
        if self.jointExtremes is None:
            self.jointExtremes = JointExtremes()

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)