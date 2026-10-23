using UnrealBuildTool;

public class ZaneArenaEditorTarget : TargetRules
{
	public ZaneArenaEditorTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Editor;
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("ZaneArena");
	}
}
