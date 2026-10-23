#include "ZaneAssets.h"

#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "MeshDescription.h"
#include "Misc/FileHelper.h"
#include "Modules/ModuleManager.h"
#include "StaticMeshAttributes.h"
#include "TextureResource.h"

DEFINE_LOG_CATEGORY_STATIC(LogZaneAssets, Log, All);

bool ZaneAssets::LoadZMesh(const FString& Path, FZMesh& Out)
{
	TArray<uint8> Raw;
	if (!FFileHelper::LoadFileToArray(Raw, *Path) || Raw.Num() < 20 || FMemory::Memcmp(Raw.GetData(), "ZMSH", 4) != 0)
	{
		UE_LOG(LogZaneAssets, Warning, TEXT("not a zmesh: %s"), *Path);
		return false;
	}
	uint32 Head[4];
	FMemory::Memcpy(Head, Raw.GetData() + 4, sizeof(Head));
	const int64 NV = Head[1], NT = Head[2];
	const bool bUV = (Head[3] & 1) != 0;
	const int64 Need = 20 + NV * 24 + (bUV ? NV * 8 : 0) + NT * 12;
	if (Raw.Num() < Need)
	{
		UE_LOG(LogZaneAssets, Warning, TEXT("truncated zmesh: %s"), *Path);
		return false;
	}
	const uint8* At = Raw.GetData() + 20;
	Out.Positions.SetNumUninitialized(NV);
	FMemory::Memcpy(Out.Positions.GetData(), At, NV * 12);
	At += NV * 12;
	Out.Normals.SetNumUninitialized(NV);
	FMemory::Memcpy(Out.Normals.GetData(), At, NV * 12);
	At += NV * 12;
	Out.UVs.Reset();
	if (bUV)
	{
		Out.UVs.SetNumUninitialized(NV);
		FMemory::Memcpy(Out.UVs.GetData(), At, NV * 8);
		At += NV * 8;
	}
	Out.Indices.SetNumUninitialized(NT * 3);
	FMemory::Memcpy(Out.Indices.GetData(), At, NT * 12);
	return true;
}

UStaticMesh* ZaneAssets::BuildStaticMesh(UObject* Outer, const FZMesh& M, FName Name)
{
	FMeshDescription Desc;
	FStaticMeshAttributes Attributes(Desc);
	Attributes.Register();
	TVertexAttributesRef<FVector3f> Positions = Attributes.GetVertexPositions();
	TVertexInstanceAttributesRef<FVector3f> Normals = Attributes.GetVertexInstanceNormals();
	TVertexInstanceAttributesRef<FVector3f> Tangents = Attributes.GetVertexInstanceTangents();
	TVertexInstanceAttributesRef<float> Signs = Attributes.GetVertexInstanceBinormalSigns();
	TVertexInstanceAttributesRef<FVector2f> UVs = Attributes.GetVertexInstanceUVs();

	const int32 NV = M.Positions.Num();
	const int32 NT = M.Indices.Num() / 3;
	Desc.ReserveNewVertices(NV);
	Desc.ReserveNewVertexInstances(NT * 3);
	Desc.ReserveNewTriangles(NT);
	TArray<FVertexID> Ids;
	Ids.SetNumUninitialized(NV);
	for (int32 i = 0; i < NV; ++i)
	{
		Ids[i] = Desc.CreateVertex();
		Positions[Ids[i]] = M.Positions[i];
	}
	const FPolygonGroupID Group = Desc.CreatePolygonGroup();
	Attributes.GetPolygonGroupMaterialSlotNames()[Group] = FName(TEXT("Surface"));
	const bool bUV = M.UVs.Num() == NV;
	FVertexInstanceID Corners[3];
	for (int32 t = 0; t < NT; ++t)
	{
		for (int32 c = 0; c < 3; ++c)
		{
			const uint32 I = M.Indices[t * 3 + c];
			if (I >= uint32(NV))
			{
				return nullptr;
			}
			const FVertexInstanceID Inst = Desc.CreateVertexInstance(Ids[I]);
			const FVector3f N = M.Normals[I].GetSafeNormal(UE_SMALL_NUMBER, FVector3f::UpVector);
			// any tangent square to the normal: nothing here is normal-mapped
			const FVector3f Ref = FMath::Abs(N.Z) < 0.9f ? FVector3f::UpVector : FVector3f::ForwardVector;
			Normals[Inst] = N;
			Tangents[Inst] = FVector3f::CrossProduct(Ref, N).GetSafeNormal();
			Signs[Inst] = 1.f;
			UVs.Set(Inst, 0, bUV ? M.UVs[I] : FVector2f::ZeroVector);
			Corners[c] = Inst;
		}
		Desc.CreateTriangle(Group, MakeArrayView(Corners, 3));
	}

	UStaticMesh* Mesh = NewObject<UStaticMesh>(Outer, Name);
	Mesh->GetStaticMaterials().Add(FStaticMaterial(nullptr, FName(TEXT("Surface")), FName(TEXT("Surface"))));
	UStaticMesh::FBuildMeshDescriptionsParams Params;
	Params.bBuildSimpleCollision = false;
	Params.bFastBuild = true;
	TArray<const FMeshDescription*> Descs;
	Descs.Add(&Desc);
	Mesh->BuildFromMeshDescriptions(Descs, Params);
	return Mesh;
}

UTexture2D* ZaneAssets::LoadTexture(const FString& Path, bool bSRGB, bool bNearest)
{
	TArray<uint8> File;
	if (!FFileHelper::LoadFileToArray(File, *Path))
	{
		UE_LOG(LogZaneAssets, Warning, TEXT("no image at %s"), *Path);
		return nullptr;
	}
	IImageWrapperModule& Wrappers = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
	const EImageFormat Format = Wrappers.DetectImageFormat(File.GetData(), File.Num());
	TSharedPtr<IImageWrapper> Wrapper = Wrappers.CreateImageWrapper(Format);
	TArray<uint8> Pixels;
	if (!Wrapper.IsValid() || !Wrapper->SetCompressed(File.GetData(), File.Num())
		|| !Wrapper->GetRaw(ERGBFormat::BGRA, 8, Pixels))
	{
		UE_LOG(LogZaneAssets, Warning, TEXT("cannot decode %s"), *Path);
		return nullptr;
	}
	int32 W = Wrapper->GetWidth(), H = Wrapper->GetHeight();
	UTexture2D* Texture = UTexture2D::CreateTransient(W, H, PF_B8G8R8A8);
	if (!Texture)
	{
		return nullptr;
	}
	Texture->SRGB = bSRGB;
	Texture->AddressX = TA_Wrap;
	Texture->AddressY = TA_Wrap;
	Texture->LODGroup = TEXTUREGROUP_World;
	Texture->Filter = bNearest ? TF_Nearest : TF_Default;
	FTexturePlatformData* Data = Texture->GetPlatformData();
	{
		FTexture2DMipMap& Top = Data->Mips[0];
		void* Dest = Top.BulkData.Lock(LOCK_READ_WRITE);
		FMemory::Memcpy(Dest, Pixels.GetData(), Pixels.Num());
		Top.BulkData.Unlock();
	}
	// the rest of the chain, 2x2 box filtered
	TArray<uint8> Prev = MoveTemp(Pixels);
	while (W > 1 || H > 1)
	{
		const int32 NW = FMath::Max(1, W / 2), NH = FMath::Max(1, H / 2);
		TArray<uint8> Next;
		Next.SetNumUninitialized(NW * NH * 4);
		for (int32 y = 0; y < NH; ++y)
		{
			const int32 y0 = FMath::Min(2 * y, H - 1), y1 = FMath::Min(2 * y + 1, H - 1);
			for (int32 x = 0; x < NW; ++x)
			{
				const int32 x0 = FMath::Min(2 * x, W - 1), x1 = FMath::Min(2 * x + 1, W - 1);
				for (int32 c = 0; c < 4; ++c)
				{
					const int32 Sum = Prev[(y0 * W + x0) * 4 + c] + Prev[(y0 * W + x1) * 4 + c]
						+ Prev[(y1 * W + x0) * 4 + c] + Prev[(y1 * W + x1) * 4 + c];
					Next[(y * NW + x) * 4 + c] = uint8((Sum + 2) / 4);
				}
			}
		}
		FTexture2DMipMap* Mip = new FTexture2DMipMap();
		Mip->SizeX = NW;
		Mip->SizeY = NH;
		Mip->SizeZ = 1;
		Data->Mips.Add(Mip);
		Mip->BulkData.Lock(LOCK_READ_WRITE);
		void* Dest = Mip->BulkData.Realloc(Next.Num());
		FMemory::Memcpy(Dest, Next.GetData(), Next.Num());
		Mip->BulkData.Unlock();
		Prev = MoveTemp(Next);
		W = NW;
		H = NH;
	}
	Texture->UpdateResource();
	return Texture;
}
