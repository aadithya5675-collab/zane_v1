// Loading what sim/unreal_link.py exports: .zmesh meshes and images.
#pragma once

#include "CoreMinimal.h"

class UStaticMesh;
class UTexture2D;

/** A mesh as written by write_zmesh(): already in Unreal's frame, in cm. */
struct FZMesh
{
	TArray<FVector3f> Positions;
	TArray<FVector3f> Normals;
	TArray<FVector2f> UVs;          // empty when the file has none
	TArray<uint32> Indices;
};

namespace ZaneAssets
{
	bool LoadZMesh(const FString& Path, FZMesh& Out);

	/** A static mesh built at runtime (one material slot), for any component. */
	UStaticMesh* BuildStaticMesh(UObject* Outer, const FZMesh& Mesh, FName Name);

	/** PNG/JPEG -> texture with a full mip chain (a transient texture has
	 *  none, and a sand bed without mips shimmers). ``bNearest`` for a
	 *  palette, whose entries must not blend. */
	UTexture2D* LoadTexture(const FString& Path, bool bSRGB, bool bNearest = false);
}
