using UnrealBuildTool;

public class ZaneArena : ModuleRules
{
	public ZaneArena(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core", "CoreUObject", "Engine", "InputCore", "RenderCore", "RHI",
			"ProceduralMeshComponent", "MeshDescription", "StaticMeshDescription",
			"Json", "ImageWrapper"
		});
	}
}
