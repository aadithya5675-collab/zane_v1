// Unreal's end of the shared-memory block that sim/unreal_link.py writes.
#pragma once

#include "CoreMinimal.h"

// Byte offsets into the block's header. Mirrors FIELDS in sim/unreal_link.py.
namespace ZaneLinkLayout
{
	constexpr int32 Magic = 0;
	constexpr int32 Version = 8;
	constexpr int32 TotalBytes = 12;
	constexpr int32 Seq = 16;
	constexpr int32 SceneId = 20;
	constexpr int32 TerrainVersion = 24;
	constexpr int32 NCol = 28;
	constexpr int32 NRow = 32;
	constexpr int32 NBodies = 36;
	constexpr int32 GrainCapacity = 40;
	constexpr int32 GrainCount = 44;
	constexpr int32 SimTime = 48;
	constexpr int32 ResCm = 56;
	constexpr int32 GrainRadiusCm = 60;
	constexpr int32 CamPos = 64;
	constexpr int32 CamForward = 76;
	constexpr int32 CamUp = 88;
	constexpr int32 CamFovy = 100;
	constexpr int32 HudLen = 104;
	constexpr int32 KeyHead = 108;
	constexpr int32 UeHeartbeat = 112;
	constexpr int32 PyHeartbeat = 116;
	constexpr int32 OffBodies = 120;
	constexpr int32 OffHeights = 124;
	constexpr int32 OffShade = 128;
	constexpr int32 OffGrainIdx = 132;
	constexpr int32 OffGrainPos = 136;
	constexpr int32 OffHud = 140;
	constexpr int32 OffKeys = 144;
	constexpr int32 Command = 148;
	constexpr int32 ViewRequest = 152;
	constexpr int32 ViewYaw = 156;
	constexpr int32 ViewPitch = 160;
	constexpr int32 ViewDistance = 164;
	constexpr int32 InSeq = 168;          // held keys, written by us every frame
	constexpr int32 InDrive = 172;
	constexpr int32 InSteer = 176;
	constexpr int32 InBucket = 180;
	constexpr int32 InFlags = 184;
	constexpr int32 Telemetry = 256;      // 16 floats, see ZaneTelemetry
	constexpr int32 SceneDir = 512;
	constexpr int32 SceneDirBytes = 1024;

	constexpr uint32 ExpectedVersion = 1;
	constexpr int32 MaxBodies = 32;
	constexpr int32 MaxGrains = 4096;
	constexpr int32 MaxKeys = 64;
	constexpr int32 HudBytes = 4096;
}

// Telemetry slots (TELEMETRY in sim/unreal_link.py).
namespace ZaneTelemetry
{
	enum : int32
	{
		Speed, Left, Right, DutyLeft, DutyRight, BucketDeg, BucketTargetDeg, PayloadKg,
		Volts, Soc, Wh, Slip, SinkMm, SimRate, Mode, Amps, Count
	};
}

/** A view of the named file mapping "ZaneArenaLink" the simulator creates. */
class FZaneLink
{
public:
	~FZaneLink();

	/** Map the block if the simulator has created it; cheap to retry. */
	bool Open();
	void Close();
	bool IsOpen() const { return Base != nullptr; }

	/** The simulator has written a complete header of the version we read. */
	bool IsValid() const;

	uint32 ReadU32(int32 Offset) const;
	float ReadF32(int32 Offset) const;
	double ReadF64(int32 Offset) const;
	FVector ReadVec3(int32 Offset) const;
	void WriteU32(int32 Offset, uint32 Value);
	void WriteF32(int32 Offset, float Value);
	const uint8* At(uint32 Offset) const { return Base + Offset; }
	bool Contains(uint32 Offset, uint32 Bytes) const { return uint64(Offset) + Bytes <= Size; }

	FString ReadSceneDir() const;
	FString ReadHud() const;

	/** Queue a key press (GLFW numbering) for the simulator. */
	void PushKey(uint32 Code);

private:
	void* Handle = nullptr;
	uint8* Base = nullptr;
	uint32 Size = 0;
};
