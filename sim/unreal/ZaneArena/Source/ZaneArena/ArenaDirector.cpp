#include "ArenaDirector.h"

#include "Components/DirectionalLightComponent.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/PostProcessComponent.h"
#include "Components/SkyAtmosphereComponent.h"
#include "Components/SkyLightComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/VolumetricCloudComponent.h"
#include "Dom/JsonObject.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "HAL/PlatformMisc.h"
#include "HAL/PlatformTime.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Math/RandomStream.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "ProceduralMeshComponent.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "ZaneAssets.h"

DEFINE_LOG_CATEGORY_STATIC(LogZaneArena, Log, All);

namespace
{
	UMaterialInterface* FindMaterial(const TCHAR* Path)
	{
		UMaterialInterface* Found = LoadObject<UMaterialInterface>(nullptr, Path);
		if (!Found)
		{
			UE_LOG(LogZaneArena, Error, TEXT("missing %s -- run python sim/unreal/build.py"), Path);
			Found = UMaterial::GetDefaultMaterial(MD_Surface);
		}
		return Found;
	}

	TArray<double> Numbers(const TSharedPtr<FJsonObject>& Object, const TCHAR* Field)
	{
		TArray<double> Out;
		const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
		if (Object.IsValid() && Object->TryGetArrayField(Field, Values))
		{
			for (const TSharedPtr<FJsonValue>& Value : *Values)
			{
				Out.Add(Value->AsNumber());
			}
		}
		return Out;
	}

	float Number(const TSharedPtr<FJsonObject>& Object, const TCHAR* Field, float Default)
	{
		double Value = Default;
		if (Object.IsValid())
		{
			Object->TryGetNumberField(Field, Value);
		}
		return static_cast<float>(Value);
	}

	/** The tiles (at most two, where tiles share a border) holding grid line i. */
	int32 TilesOf(int32 i, int32 TileSize, int32 Tiles, int32 Out[2])
	{
		int32 N = 0;
		const int32 t = i / TileSize;
		if (t < Tiles)
		{
			Out[N++] = t;
		}
		if (i % TileSize == 0 && t - 1 >= 0 && t - 1 < Tiles)
		{
			Out[N++] = t - 1;
		}
		return N;
	}
}

AArenaDirector::AArenaDirector()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PrePhysics;

	Root = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	Root->SetMobility(EComponentMobility::Movable);
	RootComponent = Root;

	// A late-morning sun over an open yard; the sky, its light and the
	// exposure all follow from it.
	Sun = CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("Sun"));
	Sun->SetupAttachment(Root);
	Sun->SetMobility(EComponentMobility::Movable);
	Sun->SetRelativeRotation(FRotator(-38.0, 125.0, 0.0));
	Sun->Intensity = 10.f;
	Sun->bUseTemperature = true;
	Sun->Temperature = 5700.f;
	Sun->bAtmosphereSunLight = true;

	Atmosphere = CreateDefaultSubobject<USkyAtmosphereComponent>(TEXT("Atmosphere"));
	Atmosphere->SetupAttachment(Root);
	Atmosphere->TransformMode = ESkyAtmosphereTransformMode::PlanetTopAtComponentTransform;
	Atmosphere->SetRelativeLocation(FVector(0.0, 0.0, -100.0));

	SkyLight = CreateDefaultSubobject<USkyLightComponent>(TEXT("SkyLight"));
	SkyLight->SetupAttachment(Root);
	SkyLight->SetMobility(EComponentMobility::Movable);
	SkyLight->bRealTimeCapture = true;
	SkyLight->SourceType = SLS_CapturedScene;

	Fog = CreateDefaultSubobject<UExponentialHeightFogComponent>(TEXT("Fog"));
	Fog->SetupAttachment(Root);
	Fog->FogDensity = 0.004f;
	Fog->FogHeightFalloff = 0.05f;

	// fair-weather cumulus far overhead, lit by the same sun
	Clouds = CreateDefaultSubobject<UVolumetricCloudComponent>(TEXT("Clouds"));
	Clouds->SetupAttachment(Root);

	Post = CreateDefaultSubobject<UPostProcessComponent>(TEXT("Post"));
	Post->SetupAttachment(Root);
	Post->bUnbound = true;
	FPostProcessSettings& S = Post->Settings;
	S.bOverride_MotionBlurAmount = true;
	S.MotionBlurAmount = 0.25f;
	S.bOverride_VignetteIntensity = true;
	S.VignetteIntensity = 0.25f;
	S.bOverride_AutoExposureBias = true;
	S.AutoExposureBias = 0.3f;
}

void AArenaDirector::BeginPlay()
{
	Super::BeginPlay();
	LitMaterial = FindMaterial(TEXT("/Game/Zane/M_ZaneLit.M_ZaneLit"));
	GlassMaterial = FindMaterial(TEXT("/Game/Zane/M_ZaneGlass.M_ZaneGlass"));
	SandMaterial = FindMaterial(TEXT("/Game/Zane/M_ZaneSand.M_ZaneSand"));
	GrainMaterial = FindMaterial(TEXT("/Game/Zane/M_ZaneGrain.M_ZaneGrain"));
}

void AArenaDirector::EndPlay(const EEndPlayReason::Type Reason)
{
	ClearScene();
	Link.Close();
	Super::EndPlay(Reason);
}

void AArenaDirector::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	using namespace ZaneLinkLayout;
	SinceBeat += DeltaSeconds;
	if (!Link.IsOpen())
	{
		RetryIn -= DeltaSeconds;
		if (RetryIn > 0.f)
		{
			return;
		}
		RetryIn = 1.f;
		if (!Link.Open())
		{
			return;
		}
	}
	if (!Link.IsValid())
	{
		return;
	}
	Link.WriteU32(UeHeartbeat, ++UeBeat);
	const uint32 Beat = Link.ReadU32(PyHeartbeat);
	if (Beat != LastPyBeat)
	{
		LastPyBeat = Beat;
		SinceBeat = 0.f;
	}
	const uint32 Scene = Link.ReadU32(SceneId);
	if (Scene != 0 && Scene != LoadedScene)
	{
		LoadScene(Link.ReadSceneDir());
		LoadedScene = Scene;
	}
	if (LoadedScene == 0)
	{
		return;
	}
	ReadFrame();
	ApplyBodies();
	if (bTerrainPending)
	{
		MarkChangedTiles();
		bTerrainPending = false;
	}
	ApplyGrains();
}

// ------------------------------------------------------------------ the link
void AArenaDirector::ReadFrame()
{
	using namespace ZaneLinkLayout;
	const uint32 S1 = Link.ReadU32(Seq);
	if (S1 & 1u)
	{
		return;                          // mid-write: keep last frame's state
	}
	FPlatformMisc::MemoryBarrier();

	const int32 NB = FMath::Min<int32>(Link.ReadU32(ZaneLinkLayout::NBodies), MaxBodies);
	const uint32 OffB = Link.ReadU32(OffBodies);
	if (!Link.Contains(OffB, NB * 28))
	{
		return;
	}
	TArray<float> Pose;
	Pose.SetNumUninitialized(NB * 7);
	FMemory::Memcpy(Pose.GetData(), Link.At(OffB), NB * 28);

	const int32 NG = FMath::Min<int32>(Link.ReadU32(GrainCount), FMath::Min(MaxGrains, GrainCapacity));
	const uint32 OffI = Link.ReadU32(OffGrainIdx), OffP = Link.ReadU32(OffGrainPos);
	TArray<uint32> Idx;
	TArray<float> Pos;
	if (NG > 0 && Link.Contains(OffI, NG * 4) && Link.Contains(OffP, NG * 12))
	{
		Idx.SetNumUninitialized(NG);
		Pos.SetNumUninitialized(NG * 3);
		FMemory::Memcpy(Idx.GetData(), Link.At(OffI), NG * 4);
		FMemory::Memcpy(Pos.GetData(), Link.At(OffP), NG * 12);
	}

	const FVector NewCamPos = Link.ReadVec3(ZaneLinkLayout::CamPos);
	const FVector NewCamForward = Link.ReadVec3(ZaneLinkLayout::CamForward);
	const FVector NewCamUp = Link.ReadVec3(ZaneLinkLayout::CamUp);
	const float NewFovy = Link.ReadF32(ZaneLinkLayout::CamFovy);
	FString Hud = Link.ReadHud();

	const uint32 BedVersion = Link.ReadU32(ZaneLinkLayout::TerrainVersion);
	bool bNewTerrain = false;
	const int32 Cells = NCol * NRow;
	if (BedVersion != AppliedTerrain && Cells > 0 && int32(Link.ReadU32(ZaneLinkLayout::NCol)) == NCol
		&& int32(Link.ReadU32(ZaneLinkLayout::NRow)) == NRow)
	{
		const uint32 OffH = Link.ReadU32(OffHeights), OffS = Link.ReadU32(OffShade);
		if (Link.Contains(OffH, Cells * 4) && Link.Contains(OffS, Cells * 4))
		{
			FMemory::Memcpy(NewHeights.GetData(), Link.At(OffH), Cells * 4);
			FMemory::Memcpy(NewShade.GetData(), Link.At(OffS), Cells * 4);
			bNewTerrain = true;
		}
	}

	FPlatformMisc::MemoryBarrier();
	if (Link.ReadU32(Seq) != S1)
	{
		return;                          // torn by a write: try again next frame
	}
	NBodies = NB;
	BodyPose = MoveTemp(Pose);
	LiveGrains = Idx.Num();
	GrainIdx = MoveTemp(Idx);
	GrainPos = MoveTemp(Pos);
	CamPos = NewCamPos;
	CamForward = NewCamForward.GetSafeNormal(UE_SMALL_NUMBER, FVector::ForwardVector);
	CamUp = NewCamUp.GetSafeNormal(UE_SMALL_NUMBER, FVector::UpVector);
	CamFovy = NewFovy > 1.f ? NewFovy : 50.f;
	HudText = MoveTemp(Hud);
	if (bNewTerrain)
	{
		AppliedTerrain = BedVersion;
		bTerrainPending = true;
	}
}

void AArenaDirector::SendKey(uint32 Code)
{
	Link.PushKey(Code);
}

void AArenaDirector::SendInput(float Drive, float Steer, float Bucket, uint32 Flags)
{
	using namespace ZaneLinkLayout;
	if (!Link.IsOpen() || !Link.IsValid())
	{
		return;
	}
	Link.WriteF32(InDrive, Drive);
	Link.WriteF32(InSteer, Steer);
	Link.WriteF32(InBucket, Bucket);
	Link.WriteU32(InFlags, Flags);
	FPlatformMisc::MemoryBarrier();
	Link.WriteU32(InSeq, ++InputSeq);
}

bool AArenaDirector::GetTelemetry(float (&Out)[ZaneTelemetry::Count]) const
{
	if (!IsConnected())
	{
		return false;
	}
	for (int32 i = 0; i < ZaneTelemetry::Count; ++i)
	{
		Out[i] = Link.ReadF32(ZaneLinkLayout::Telemetry + 4 * i);
	}
	return true;
}

bool AArenaDirector::IsConnected() const
{
	return Link.IsOpen() && Link.IsValid() && SinceBeat < 2.f;
}

// ------------------------------------------------------------------ the scene
void AArenaDirector::ClearScene()
{
	for (UActorComponent* Part : Parts)
	{
		if (Part)
		{
			Part->DestroyComponent();
		}
	}
	for (UInstancedStaticMeshComponent* Grain : Grains)
	{
		if (Grain)
		{
			Grain->DestroyComponent();
		}
	}
	for (USceneComponent* Body : Bodies)
	{
		if (Body)
		{
			Body->DestroyComponent();
		}
	}
	if (Terrain)
	{
		Terrain->DestroyComponent();
		Terrain = nullptr;
	}
	Parts.Reset();
	Grains.Reset();
	Bodies.Reset();
	Meshes.Reset();
	Textures.Reset();
	SandMID = nullptr;
	GrainMID = nullptr;
	GrainXforms.Reset();
	LastLive.Reset();
	LiveGrains = 0;
	NBodies = 0;
	AppliedTerrain = 0;
	NCol = NRow = 0;
}

void AArenaDirector::LoadScene(const FString& Dir)
{
	ClearScene();
	const double Start = FPlatformTime::Seconds();
	FString Text;
	if (!FFileHelper::LoadFileToString(Text, *FPaths::Combine(Dir, TEXT("scene.json"))))
	{
		UE_LOG(LogZaneArena, Error, TEXT("no scene.json in %s"), *Dir);
		return;
	}
	TSharedPtr<FJsonObject> Json;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Text);
	if (!FJsonSerializer::Deserialize(Reader, Json) || !Json.IsValid())
	{
		UE_LOG(LogZaneArena, Error, TEXT("unreadable scene.json in %s"), *Dir);
		return;
	}
	BuildObjects(Json, Dir);
	BuildTerrain(Json, Dir);
	BuildGrains(Json, Dir);
	UE_LOG(LogZaneArena, Log, TEXT("arena seed %d: %d parts, %d tiles, %d grain slots, loaded in %.2f s"),
		int32(Number(Json, TEXT("seed"), 0.f)), Parts.Num(), TilesX * TilesY, GrainCapacity,
		FPlatformTime::Seconds() - Start);
}

UTexture2D* AArenaDirector::Texture(const FString& Dir, const FString& Name, bool bSRGB, bool bNearest)
{
	const FString Key = Name + (bSRGB ? TEXT("#srgb") : TEXT("#linear")) + (bNearest ? TEXT("#nearest") : TEXT(""));
	if (TObjectPtr<UTexture2D>* Found = Textures.Find(Key))
	{
		return *Found;
	}
	UTexture2D* Loaded = ZaneAssets::LoadTexture(FPaths::Combine(Dir, Name), bSRGB, bNearest);
	Textures.Add(Key, Loaded);
	return Loaded;
}

UMaterialInstanceDynamic* AArenaDirector::MakeMaterial(const TSharedPtr<FJsonObject>& Spec, const FString& Dir)
{
	FString Kind = TEXT("lit");
	if (Spec.IsValid())
	{
		Spec->TryGetStringField(TEXT("kind"), Kind);
	}
	const bool bGlass = Kind == TEXT("glass");
	UMaterialInstanceDynamic* MID = UMaterialInstanceDynamic::Create(bGlass ? GlassMaterial : LitMaterial, this);
	const TArray<double> C = Numbers(Spec, TEXT("color"));
	const FLinearColor Colour = C.Num() >= 3 ? FLinearColor(float(C[0]), float(C[1]), float(C[2]), 1.f)
	                                         : FLinearColor(0.5f, 0.5f, 0.5f, 1.f);
	MID->SetVectorParameterValue(TEXT("BaseColor"), Colour);
	MID->SetScalarParameterValue(TEXT("Roughness"), Number(Spec, TEXT("roughness"), 0.5f));
	MID->SetScalarParameterValue(TEXT("Metallic"), Number(Spec, TEXT("metallic"), 0.f));
	if (bGlass)
	{
		MID->SetScalarParameterValue(TEXT("Opacity"), FMath::Clamp(Number(Spec, TEXT("opacity"), 0.12f), 0.03f, 1.f));
		return MID;
	}
	FString TextureName;
	if (Spec.IsValid() && Spec->TryGetStringField(TEXT("texture"), TextureName) && !TextureName.IsEmpty())
	{
		if (UTexture2D* Tex = Texture(Dir, TextureName, true))
		{
			MID->SetTextureParameterValue(TEXT("Tex"), Tex);
			MID->SetScalarParameterValue(TEXT("UseTex"), 1.f);
		}
	}
	MID->SetScalarParameterValue(TEXT("UVScale"), Number(Spec, TEXT("uv_per_m"), 1.f));
	return MID;
}

void AArenaDirector::BuildObjects(const TSharedPtr<FJsonObject>& Json, const FString& Dir)
{
	const TArray<TSharedPtr<FJsonValue>>* Names = nullptr;
	if (Json->TryGetArrayField(TEXT("bodies"), Names))
	{
		for (const TSharedPtr<FJsonValue>& Name : *Names)
		{
			USceneComponent* Body = NewObject<USceneComponent>(this, FName(*Name->AsString()));
			Body->SetMobility(EComponentMobility::Movable);
			Body->SetupAttachment(Root);
			Body->RegisterComponent();
			Bodies.Add(Body);
		}
	}
	const TArray<TSharedPtr<FJsonValue>>* Objects = nullptr;
	if (!Json->TryGetArrayField(TEXT("objects"), Objects))
	{
		return;
	}
	TMap<FString, UStaticMesh*> ByFile;
	for (const TSharedPtr<FJsonValue>& Value : *Objects)
	{
		const TSharedPtr<FJsonObject> Object = Value->AsObject();
		if (!Object.IsValid())
		{
			continue;
		}
		const FString File = Object->GetStringField(TEXT("mesh"));
		UStaticMesh* Mesh = ByFile.FindRef(File);
		if (!Mesh)
		{
			FZMesh Data;
			if (!ZaneAssets::LoadZMesh(FPaths::Combine(Dir, File), Data))
			{
				continue;
			}
			const FName MeshName = MakeUniqueObjectName(this, UStaticMesh::StaticClass(),
				FName(*FPaths::GetBaseFilename(File)));
			Mesh = ZaneAssets::BuildStaticMesh(this, Data, MeshName);
			if (!Mesh)
			{
				continue;
			}
			ByFile.Add(File, Mesh);
			Meshes.Add(Mesh);
		}
		const int32 BodyIndex = int32(Number(Object, TEXT("body"), -1.f));
		USceneComponent* Parent = Bodies.IsValidIndex(BodyIndex) ? Bodies[BodyIndex].Get() : Root.Get();
		UStaticMeshComponent* Part = NewObject<UStaticMeshComponent>(this);
		Part->SetMobility(EComponentMobility::Movable);
		Part->SetStaticMesh(Mesh);
		Part->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		bool bShadow = true;
		Object->TryGetBoolField(TEXT("shadow"), bShadow);
		Part->SetCastShadow(bShadow);
		Part->SetMaterial(0, MakeMaterial(Object->GetObjectField(TEXT("material")), Dir));
		const TArray<double> P = Numbers(Object, TEXT("pos"));
		const TArray<double> Q = Numbers(Object, TEXT("quat"));
		if (P.Num() == 3 && Q.Num() == 4)
		{
			Part->SetRelativeLocationAndRotation(FVector(P[0], P[1], P[2]),
				FQuat(Q[0], Q[1], Q[2], Q[3]).GetNormalized());
		}
		Part->SetupAttachment(Parent);
		Part->RegisterComponent();
		Parts.Add(Part);
	}
}

void AArenaDirector::ApplyBodies()
{
	const int32 N = FMath::Min(NBodies, Bodies.Num());
	for (int32 b = 0; b < N && BodyPose.Num() >= (b + 1) * 7; ++b)
	{
		const float* P = &BodyPose[b * 7];
		const FQuat Q = FQuat(P[3], P[4], P[5], P[6]).GetNormalized();
		Bodies[b]->SetWorldLocationAndRotation(FVector(P[0], P[1], P[2]), Q);
	}
}

FVector AArenaDirector::GetRoverLocation() const
{
	return Bodies.Num() ? Bodies[0]->GetComponentLocation() : GetArenaCentre();
}

FQuat AArenaDirector::GetRoverRotation() const
{
	return Bodies.Num() ? Bodies[0]->GetComponentQuat() : FQuat::Identity;
}

void AArenaDirector::GetWebcam(FVector& Pos, FVector& Forward, FVector& Up, float& FovyDeg) const
{
	Pos = CamPos;
	Forward = CamForward;
	Up = CamUp;
	FovyDeg = CamFovy;
}

FVector AArenaDirector::GetArenaCentre() const
{
	return FVector(LengthCm / 2.0, -WidthCm / 2.0, 0.0);
}

float AArenaDirector::GetArenaSize() const
{
	return FMath::Max(LengthCm, WidthCm);
}

uint32 AArenaDirector::GetViewRequest(float& Yaw, float& Pitch, float& Distance) const
{
	if (!Link.IsOpen() || !Link.IsValid())
	{
		return 0;
	}
	Yaw = Link.ReadF32(ZaneLinkLayout::ViewYaw);
	Pitch = Link.ReadF32(ZaneLinkLayout::ViewPitch);
	Distance = Link.ReadF32(ZaneLinkLayout::ViewDistance);
	return Link.ReadU32(ZaneLinkLayout::ViewRequest);
}

// ------------------------------------------------------------------ the sand bed
void AArenaDirector::BuildTerrain(const TSharedPtr<FJsonObject>& Json, const FString& Dir)
{
	const TSharedPtr<FJsonObject>* Found = nullptr;
	if (!Json->TryGetObjectField(TEXT("terrain"), Found))
	{
		return;
	}
	const TSharedPtr<FJsonObject>& T = *Found;
	NCol = int32(Number(T, TEXT("ncol"), 0.f));
	NRow = int32(Number(T, TEXT("nrow"), 0.f));
	ResCm = Number(T, TEXT("res_cm"), 1.5625f);
	TileSize = FMath::Max(8, int32(Number(T, TEXT("tile"), 64.f)));
	LengthCm = Number(T, TEXT("length_cm"), (NCol - 1) * ResCm);
	WidthCm = Number(T, TEXT("width_cm"), (NRow - 1) * ResCm);
	if (NCol < 2 || NRow < 2)
	{
		return;
	}
	TilesX = FMath::DivideAndRoundUp(NCol - 1, TileSize);
	TilesY = FMath::DivideAndRoundUp(NRow - 1, TileSize);
	const int32 Cells = NCol * NRow;
	Heights.Init(0.f, Cells);
	Shade.Init(0, Cells * 4);
	NewHeights = Heights;
	NewShade = Shade;
	TileDirty.Init(false, TilesX * TilesY);

	// Start from the bed as it is now (read without the seqlock: a torn
	// read is mended by the next terrain update).
	using namespace ZaneLinkLayout;
	const uint32 OffH = Link.ReadU32(OffHeights), OffS = Link.ReadU32(OffShade);
	if (int32(Link.ReadU32(ZaneLinkLayout::NCol)) == NCol && int32(Link.ReadU32(ZaneLinkLayout::NRow)) == NRow
		&& Link.Contains(OffH, Cells * 4) && Link.Contains(OffS, Cells * 4))
	{
		FMemory::Memcpy(Heights.GetData(), Link.At(OffH), Cells * 4);
		FMemory::Memcpy(Shade.GetData(), Link.At(OffS), Cells * 4);
		AppliedTerrain = Link.ReadU32(ZaneLinkLayout::TerrainVersion);
	}

	Terrain = NewObject<UProceduralMeshComponent>(this, TEXT("Sand"));
	Terrain->SetMobility(EComponentMobility::Movable);
	Terrain->bUseAsyncCooking = true;
	Terrain->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Terrain->SetupAttachment(Root);
	Terrain->RegisterComponent();

	SandMID = UMaterialInstanceDynamic::Create(SandMaterial, this);
	FString Name;
	if (T->TryGetStringField(TEXT("albedo"), Name))
	{
		if (UTexture2D* Albedo = Texture(Dir, Name, true))
		{
			SandMID->SetTextureParameterValue(TEXT("Albedo"), Albedo);
		}
	}
	if (T->TryGetStringField(TEXT("detail_normal"), Name))
	{
		if (UTexture2D* Detail = Texture(Dir, Name, false))
		{
			SandMID->SetTextureParameterValue(TEXT("DetailNormal"), Detail);
		}
	}
	// the M-sand grains close up: their colours modulate the bed about the
	// tile's own mean, so the bed keeps its colour from afar
	if (T->TryGetStringField(TEXT("detail_albedo"), Name))
	{
		if (UTexture2D* GrainTile = Texture(Dir, Name, true))
		{
			SandMID->SetTextureParameterValue(TEXT("DetailAlbedo"), GrainTile);
		}
	}
	const TArray<double> Mean = Numbers(T, TEXT("detail_mean"));
	if (Mean.Num() >= 3)
	{
		SandMID->SetVectorParameterValue(TEXT("DetailMean"),
			FLinearColor(float(Mean[0]), float(Mean[1]), float(Mean[2]), 1.f));
	}
	SandMID->SetScalarParameterValue(TEXT("DetailScale"), Number(T, TEXT("detail_per_m"), 5.0f) / 100.f);
	for (int32 Tile = 0; Tile < TilesX * TilesY; ++Tile)
	{
		RebuildTile(Tile, true);
		Terrain->SetMaterial(Tile, SandMID);
	}
}

void AArenaDirector::RebuildTile(int32 Tile, bool bCreate)
{
	const int32 tx = Tile % TilesX, ty = Tile / TilesX;
	const int32 c0 = tx * TileSize, c1 = FMath::Min(c0 + TileSize, NCol - 1);
	const int32 r0 = ty * TileSize, r1 = FMath::Min(r0 + TileSize, NRow - 1);
	const int32 W = c1 - c0 + 1, H = r1 - r0 + 1;
	TArray<FVector> Verts;
	TArray<FVector> Normals;
	TArray<FVector2D> UV;
	TArray<FLinearColor> Colours;
	TArray<FProcMeshTangent> Tangents;
	Verts.SetNumUninitialized(W * H);
	Normals.SetNumUninitialized(W * H);
	UV.SetNumUninitialized(W * H);
	Colours.SetNumUninitialized(W * H);
	Tangents.Init(FProcMeshTangent(1.f, 0.f, 0.f), W * H);
	const float* Hg = Heights.GetData();
	for (int32 r = r0; r <= r1; ++r)
	{
		const int32 rd = FMath::Max(r - 1, 0), ru = FMath::Min(r + 1, NRow - 1);
		for (int32 c = c0; c <= c1; ++c)
		{
			const int32 k = (r - r0) * W + (c - c0);
			const int32 cl = FMath::Max(c - 1, 0), cr = FMath::Min(c + 1, NCol - 1);
			// Unreal's y is the simulator's -y, so row r sits at y = -r * res
			Verts[k] = FVector(c * ResCm, -r * ResCm, Hg[r * NCol + c]);
			const float dx = (Hg[r * NCol + cr] - Hg[r * NCol + cl]) / ((cr - cl) * ResCm);
			const float dr = (Hg[ru * NCol + c] - Hg[rd * NCol + c]) / ((ru - rd) * ResCm);
			Normals[k] = FVector(-dx, dr, 1.f).GetSafeNormal();
			UV[k] = FVector2D(double(c) / (NCol - 1), 1.0 - double(r) / (NRow - 1));
			const uint8* S = &Shade[(r * NCol + c) * 4];
			Colours[k] = FLinearColor(S[0] / 255.f, S[1] / 255.f, S[2] / 255.f, 1.f);
		}
	}
	if (bCreate)
	{
		TArray<int32> Tris;
		Tris.Reserve((W - 1) * (H - 1) * 6);
		for (int32 i = 0; i < H - 1; ++i)
		{
			for (int32 j = 0; j < W - 1; ++j)
			{
				const int32 A = i * W + j, B = A + 1, C = A + W, D = C + 1;
				Tris.Append({A, B, C, B, D, C});
			}
		}
		Terrain->CreateMeshSection_LinearColor(Tile, Verts, Tris, Normals, UV, Colours, Tangents, false);
	}
	else
	{
		Terrain->UpdateMeshSection_LinearColor(Tile, Verts, Normals, UV, Colours, Tangents);
	}
}

void AArenaDirector::MarkChangedTiles()
{
	if (!Terrain || TilesX * TilesY == 0)
	{
		return;
	}
	for (bool& Dirty : TileDirty)
	{
		Dirty = false;
	}
	const uint32* NewS = reinterpret_cast<const uint32*>(NewShade.GetData());
	const uint32* OldS = reinterpret_cast<const uint32*>(Shade.GetData());
	bool bAny = false;
	for (int32 r = 0; r < NRow; ++r)
	{
		for (int32 c = 0; c < NCol; ++c)
		{
			const int32 k = r * NCol + c;
			if (NewHeights[k] == Heights[k] && NewS[k] == OldS[k])
			{
				continue;
			}
			bAny = true;
			// the cell, and the normals of its neighbours, which read it
			for (int32 rr = FMath::Max(r - 1, 0); rr <= FMath::Min(r + 1, NRow - 1); ++rr)
			{
				int32 Ty[2];
				const int32 NTy = TilesOf(rr, TileSize, TilesY, Ty);
				for (int32 cc = FMath::Max(c - 1, 0); cc <= FMath::Min(c + 1, NCol - 1); ++cc)
				{
					int32 Tx[2];
					const int32 NTx = TilesOf(cc, TileSize, TilesX, Tx);
					for (int32 a = 0; a < NTy; ++a)
					{
						for (int32 b = 0; b < NTx; ++b)
						{
							TileDirty[Ty[a] * TilesX + Tx[b]] = true;
						}
					}
				}
			}
		}
	}
	if (!bAny)
	{
		return;
	}
	FMemory::Memcpy(Heights.GetData(), NewHeights.GetData(), Heights.Num() * sizeof(float));
	FMemory::Memcpy(Shade.GetData(), NewShade.GetData(), Shade.Num());
	for (int32 Tile = 0; Tile < TileDirty.Num(); ++Tile)
	{
		if (TileDirty[Tile])
		{
			RebuildTile(Tile, false);
		}
	}
}

// ------------------------------------------------------------------ the particles
void AArenaDirector::BuildGrains(const TSharedPtr<FJsonObject>& Json, const FString& Dir)
{
	const TSharedPtr<FJsonObject>* Found = nullptr;
	if (!Json->TryGetObjectField(TEXT("grains"), Found))
	{
		return;
	}
	const TSharedPtr<FJsonObject>& G = *Found;
	GrainCapacity = FMath::Clamp(int32(Number(G, TEXT("capacity"), 0.f)), 0, ZaneLinkLayout::MaxGrains);
	const TArray<TSharedPtr<FJsonValue>>* Variants = nullptr;
	const TArray<TSharedPtr<FJsonValue>>* Colours = nullptr;
	if (GrainCapacity == 0 || !G->TryGetArrayField(TEXT("variants"), Variants) || Variants->Num() == 0)
	{
		GrainCapacity = 0;
		return;
	}
	G->TryGetArrayField(TEXT("colors"), Colours);
	const int32 NV = Variants->Num();

	// each particle is a clump of M-sand grains; their colours come from the
	// rock's mineral palette
	GrainMID = UMaterialInstanceDynamic::Create(GrainMaterial, this);
	FString PaletteName;
	if (G->TryGetStringField(TEXT("palette"), PaletteName))
	{
		if (UTexture2D* Palette = Texture(Dir, PaletteName, true, true))
		{
			GrainMID->SetTextureParameterValue(TEXT("Palette"), Palette);
		}
	}

	// Idle grains wait just under the bed, not far away: an instance miles
	// off stretches the component's bounds over the whole shadow map.
	Parked = FTransform(FQuat::Identity, FVector(LengthCm / 2.0, -WidthCm / 2.0, -150.0), FVector(1.0e-3));

	// each slot keeps one tumble for its life: a chip, not a sphere
	FRandomStream Rng(20260925);
	GrainSpin.SetNum(GrainCapacity);
	for (FQuat& Spin : GrainSpin)
	{
		Spin = FQuat(FRotator(Rng.FRandRange(-180.f, 180.f), Rng.FRandRange(-180.f, 180.f),
		                      Rng.FRandRange(-180.f, 180.f)));
	}
	for (int32 v = 0; v < NV; ++v)
	{
		FZMesh Data;
		if (!ZaneAssets::LoadZMesh(FPaths::Combine(Dir, (*Variants)[v]->AsString()), Data))
		{
			for (UInstancedStaticMeshComponent* Made : Grains)
			{
				Made->DestroyComponent();
			}
			Grains.Reset();
			GrainXforms.Reset();
			GrainCapacity = 0;
			return;
		}
		UStaticMesh* Mesh = ZaneAssets::BuildStaticMesh(this, Data,
			MakeUniqueObjectName(this, UStaticMesh::StaticClass(), FName(TEXT("Grain"))));
		Meshes.Add(Mesh);
		UInstancedStaticMeshComponent* Chips = NewObject<UInstancedStaticMeshComponent>(this);
		Chips->SetMobility(EComponentMobility::Movable);
		Chips->SetStaticMesh(Mesh);
		Chips->SetMaterial(0, GrainMID);
		Chips->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		Chips->NumCustomDataFloats = 3;
		Chips->SetupAttachment(Root);
		Chips->RegisterComponent();
		const int32 Count = (GrainCapacity - v + NV - 1) / NV;     // slots v, v + NV, ...
		TArray<FTransform>& Xf = GrainXforms.AddDefaulted_GetRef();
		Xf.Init(Parked, Count);
		Chips->AddInstances(Xf, false, true);
		for (int32 k = 0; k < Count; ++k)
		{
			const int32 Slot = v + k * NV;
			float Rgb[3] = {0.35f, 0.33f, 0.30f};
			if (Colours && Colours->IsValidIndex(Slot))
			{
				const TArray<TSharedPtr<FJsonValue>>& C = (*Colours)[Slot]->AsArray();
				for (int32 i = 0; i < 3 && i < C.Num(); ++i)
				{
					Rgb[i] = float(C[i]->AsNumber());
				}
			}
			Chips->SetCustomData(k, MakeArrayView(Rgb, 3), false);
		}
		Chips->MarkRenderStateDirty();
		Grains.Add(Chips);
	}
}

void AArenaDirector::ApplyGrains()
{
	const int32 NV = Grains.Num();
	if (NV == 0 || (LiveGrains == 0 && LastLive.Num() == 0))
	{
		return;
	}
	for (const int32 Slot : LastLive)
	{
		GrainXforms[Slot % NV][Slot / NV] = Parked;
	}
	LastLive.Reset();
	for (int32 i = 0; i < LiveGrains; ++i)
	{
		const int32 Slot = int32(GrainIdx[i]);
		if (Slot < 0 || Slot >= GrainCapacity)
		{
			continue;
		}
		const FVector P(GrainPos[i * 3], GrainPos[i * 3 + 1], GrainPos[i * 3 + 2]);
		GrainXforms[Slot % NV][Slot / NV] = FTransform(GrainSpin[Slot], P, FVector::OneVector);
		LastLive.Add(Slot);
	}
	for (int32 v = 0; v < NV; ++v)
	{
		Grains[v]->BatchUpdateInstancesTransforms(0, GrainXforms[v], true, true, true);
	}
}
