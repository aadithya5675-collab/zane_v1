#include "ZaneLink.h"

#include "HAL/PlatformMisc.h"

#if PLATFORM_WINDOWS
#include "Windows/AllowWindowsPlatformTypes.h"
#include <windows.h>
#include "Windows/HideWindowsPlatformTypes.h"
#endif

namespace
{
	const uint8 GMagic[8] = {'Z', 'A', 'N', 'E', 'L', 'I', 'N', 'K'};
}

FZaneLink::~FZaneLink()
{
	Close();
}

bool FZaneLink::Open()
{
	if (Base)
	{
		return true;
	}
#if PLATFORM_WINDOWS
	HANDLE Mapping = OpenFileMappingW(FILE_MAP_ALL_ACCESS, false, L"ZaneArenaLink");
	if (!Mapping)
	{
		return false;
	}
	uint8* View = static_cast<uint8*>(MapViewOfFile(Mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0));
	if (!View)
	{
		CloseHandle(Mapping);
		return false;
	}
	MEMORY_BASIC_INFORMATION Info;
	VirtualQuery(View, &Info, sizeof(Info));
	Handle = Mapping;
	Base = View;
	Size = static_cast<uint32>(Info.RegionSize);
	return true;
#else
	return false;
#endif
}

void FZaneLink::Close()
{
#if PLATFORM_WINDOWS
	if (Base)
	{
		UnmapViewOfFile(Base);
	}
	if (Handle)
	{
		CloseHandle(static_cast<HANDLE>(Handle));
	}
#endif
	Base = nullptr;
	Handle = nullptr;
	Size = 0;
}

bool FZaneLink::IsValid() const
{
	using namespace ZaneLinkLayout;
	return Base && Size >= 4096 && FMemory::Memcmp(Base, GMagic, 8) == 0
		&& ReadU32(Version) == ExpectedVersion && ReadU32(TotalBytes) <= Size;
}

uint32 FZaneLink::ReadU32(int32 Offset) const
{
	return *reinterpret_cast<const volatile uint32*>(Base + Offset);
}

float FZaneLink::ReadF32(int32 Offset) const
{
	return *reinterpret_cast<const volatile float*>(Base + Offset);
}

double FZaneLink::ReadF64(int32 Offset) const
{
	return *reinterpret_cast<const volatile double*>(Base + Offset);
}

FVector FZaneLink::ReadVec3(int32 Offset) const
{
	return FVector(ReadF32(Offset), ReadF32(Offset + 4), ReadF32(Offset + 8));
}

void FZaneLink::WriteU32(int32 Offset, uint32 Value)
{
	*reinterpret_cast<volatile uint32*>(Base + Offset) = Value;
}

void FZaneLink::WriteF32(int32 Offset, float Value)
{
	*reinterpret_cast<volatile float*>(Base + Offset) = Value;
}

FString FZaneLink::ReadSceneDir() const
{
	using namespace ZaneLinkLayout;
	const ANSICHAR* Text = reinterpret_cast<const ANSICHAR*>(Base + SceneDir);
	int32 Len = 0;
	while (Len < SceneDirBytes && Text[Len] != 0)
	{
		++Len;
	}
	return FString(FUTF8ToTCHAR(Text, Len));
}

FString FZaneLink::ReadHud() const
{
	using namespace ZaneLinkLayout;
	const int32 Len = FMath::Min<int32>(ReadU32(HudLen), HudBytes);
	const uint32 Off = ReadU32(OffHud);
	if (!Contains(Off, HudBytes))
	{
		return FString();
	}
	return FString(FUTF8ToTCHAR(reinterpret_cast<const ANSICHAR*>(Base + Off), Len));
}

void FZaneLink::PushKey(uint32 Code)
{
	using namespace ZaneLinkLayout;
	if (!IsValid())
	{
		return;
	}
	const uint32 Head = ReadU32(KeyHead);
	const uint32 Off = ReadU32(OffKeys);
	WriteU32(Off + (Head % MaxKeys) * 4, Code);
	FPlatformMisc::MemoryBarrier();
	WriteU32(KeyHead, Head + 1);
}
