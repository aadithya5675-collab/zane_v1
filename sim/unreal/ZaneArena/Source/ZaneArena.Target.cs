using UnrealBuildTool;

public class ZaneArenaTarget : TargetRules
{
	public ZaneArenaTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Game;
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("ZaneArena");
	}
}
