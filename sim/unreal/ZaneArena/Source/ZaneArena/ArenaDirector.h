// Builds the arena the simulator describes and keeps it moving.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "ZaneLink.h"
#include "ArenaDirector.generated.h"

class FJsonObject;
class UDirectionalLightComponent;
class UExponentialHeightFogComponent;
class UInstancedStaticMeshComponent;
class UMaterialInstanceDynamic;
class UMaterialInterface;
class UPostProcessComponent;
class UProceduralMeshComponent;
class USkyAtmosphereComponent;
class USkyLightComponent;
class UStaticMesh;
class UTexture2D;
class UVolumetricCloudComponent;

/**
 * Reads sim/unreal_link.py's shared memory every frame. On a new scene it
 * loads the exported folder (meshes, materials, sand albedo, grain shapes);
 * then it moves the rover's bodies, re-shapes the sand bed where it changed,
 * places the particles and keeps the webcam pose and status text for the
 * player controller and HUD. It also carries the sky, sun and exposure.
 */
UCLASS()
class ZANEARENA_API AArenaDirector : public AActor
{
	GENERATED_BODY()

public:
	AArenaDirector();

	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;
	virtual void Tick(float DeltaSeconds) override;

	/** Pass a key press (GLFW numbering) to the simulator. */
	void SendKey(uint32 Code);

	/** This frame's held keys: drive (W/S), steer (A/D, + left), bucket
	 *  (R/F), flags 1 handbrake, 2 precise. */
	void SendInput(float Drive, float Steer, float Bucket, uint32 Flags);

	/** The simulator's gauges (ZaneTelemetry slots); false if not connected. */
	bool GetTelemetry(float (&Out)[ZaneTelemetry::Count]) const;

	/** The simulator is running and writing. */
	bool IsConnected() const;
	bool HasScene() const { return LoadedScene != 0; }
	const FString& GetHudText() const { return HudText; }
	FVector GetRoverLocation() const;
	FQuat GetRoverRotation() const;
	void GetWebcam(FVector& Pos, FVector& Forward, FVector& Up, float& FovyDeg) const;
	FVector GetArenaCentre() const;
	float GetArenaSize() const;

	/** A camera request from the simulator (0 = none): (counter << 8) | view;
	 *  yaw, pitch, distance are NaN where unchanged. */
	uint32 GetViewRequest(float& Yaw, float& Pitch, float& Distance) const;

private:
	void ReadFrame();
	void LoadScene(const FString& Dir);
	void ClearScene();
	void BuildObjects(const TSharedPtr<FJsonObject>& Json, const FString& Dir);
	void BuildTerrain(const TSharedPtr<FJsonObject>& Json, const FString& Dir);
	void BuildGrains(const TSharedPtr<FJsonObject>& Json, const FString& Dir);
	void ApplyBodies();
	void MarkChangedTiles();
	void RebuildTile(int32 Tile, bool bCreate);
	void ApplyGrains();
	UTexture2D* Texture(const FString& Dir, const FString& Name, bool bSRGB, bool bNearest = false);
	UMaterialInstanceDynamic* MakeMaterial(const TSharedPtr<FJsonObject>& Spec, const FString& Dir);

	FZaneLink Link;
	float RetryIn = 0.f;
	uint32 LoadedScene = 0;
	uint32 AppliedTerrain = 0;
	uint32 LastPyBeat = 0;
	float SinceBeat = 1e6f;
	uint32 UeBeat = 0;
	FString HudText;

	// ---- the sky, the sun, the exposure
	UPROPERTY() TObjectPtr<USceneComponent> Root;
	UPROPERTY() TObjectPtr<UDirectionalLightComponent> Sun;
	UPROPERTY() TObjectPtr<USkyAtmosphereComponent> Atmosphere;
	UPROPERTY() TObjectPtr<USkyLightComponent> SkyLight;
	UPROPERTY() TObjectPtr<UExponentialHeightFogComponent> Fog;
	UPROPERTY() TObjectPtr<UPostProcessComponent> Post;
	UPROPERTY() TObjectPtr<UVolumetricCloudComponent> Clouds;
	uint32 InputSeq = 0;

	// ---- the scene
	UPROPERTY() TObjectPtr<UMaterialInterface> LitMaterial;
	UPROPERTY() TObjectPtr<UMaterialInterface> GlassMaterial;
	UPROPERTY() TObjectPtr<UMaterialInterface> SandMaterial;
	UPROPERTY() TObjectPtr<UMaterialInterface> GrainMaterial;
	UPROPERTY() TArray<TObjectPtr<USceneComponent>> Bodies;
	UPROPERTY() TArray<TObjectPtr<UActorComponent>> Parts;
	UPROPERTY() TArray<TObjectPtr<UStaticMesh>> Meshes;
	UPROPERTY() TMap<FString, TObjectPtr<UTexture2D>> Textures;
	UPROPERTY() TObjectPtr<UProceduralMeshComponent> Terrain;
	UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> SandMID;
	UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> GrainMID;
	UPROPERTY() TArray<TObjectPtr<UInstancedStaticMeshComponent>> Grains;

	// ---- live state, copied out of the link
	int32 NBodies = 0;
	TArray<float> BodyPose;          // x y z (cm), qx qy qz qw per body
	FVector CamPos = FVector::ZeroVector;
	FVector CamForward = FVector::ForwardVector;
	FVector CamUp = FVector::UpVector;
	float CamFovy = 50.f;

	// ---- the sand bed: tiles of a procedural mesh, rebuilt where they change
	int32 NCol = 0, NRow = 0, TileSize = 64, TilesX = 0, TilesY = 0;
	float ResCm = 1.5625f;
	float LengthCm = 900.f, WidthCm = 500.f;
	TArray<float> Heights, NewHeights;
	TArray<uint8> Shade, NewShade;
	TArray<bool> TileDirty;
	bool bTerrainPending = false;

	// ---- the loose particles: one instanced mesh per chip shape
	int32 GrainCapacity = 0;
	int32 LiveGrains = 0;
	TArray<uint32> GrainIdx;
	TArray<float> GrainPos;
	TArray<FQuat> GrainSpin;
	TArray<TArray<FTransform>> GrainXforms;
	TArray<int32> LastLive;
	FTransform Parked;               // where idle grains wait: tiny, under the bed
};
