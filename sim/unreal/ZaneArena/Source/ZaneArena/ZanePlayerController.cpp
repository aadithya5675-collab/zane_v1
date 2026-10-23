#include "ZanePlayerController.h"

#include "ArenaDirector.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "InputCoreTypes.h"
#include "ZaneHUD.h"
#include "ZaneLink.h"

namespace
{
	// One-shot keys, sent as GLFW codes (view_unreal.py reads them).
	struct FForwarded
	{
		FKey Key;
		uint32 Code;
	};

	float Held(const APlayerController* PC, const FKey& A, const FKey& B)
	{
		return (PC->IsInputKeyDown(A) || PC->IsInputKeyDown(B)) ? 1.f : 0.f;
	}
}

AZanePlayerController::AZanePlayerController()
{
	bAutoManageActiveCameraTarget = false;
	bShowMouseCursor = false;
}

const TCHAR* AZanePlayerController::ViewName(EView V)
{
	switch (V)
	{
	case EView::Chase: return TEXT("chase");
	case EView::ChaseFar: return TEXT("far chase");
	case EView::Webcam: return TEXT("rover webcam");
	case EView::Overview: return TEXT("overview");
	case EView::Fly: return TEXT("free fly");
	}
	return TEXT("");
}

void AZanePlayerController::BeginPlay()
{
	Super::BeginPlay();
	FActorSpawnParameters Params;
	Params.Name = TEXT("ViewCamera");
	Cam = GetWorld()->SpawnActor<ACameraActor>(ACameraActor::StaticClass(), FTransform::Identity, Params);
	Cam->GetCameraComponent()->bConstrainAspectRatio = false;
	SetViewTarget(Cam);
	SetInputMode(FInputModeGameOnly());
}

AArenaDirector* AZanePlayerController::Director()
{
	if (!CachedDirector.IsValid())
	{
		for (TActorIterator<AArenaDirector> It(GetWorld()); It; ++It)
		{
			CachedDirector = *It;
			AddTickPrerequisiteActor(*It);        // move the camera after the rover
			break;
		}
	}
	return CachedDirector.Get();
}

void AZanePlayerController::PlayerTick(float DeltaTime)
{
	Super::PlayerTick(DeltaTime);
	if (WasInputKeyJustPressed(EKeys::F10))
	{
		ConsoleCommand(TEXT("quit"));
		return;
	}
	AArenaDirector* D = Director();
	HandleViewKeys();
	if (D)
	{
		SendKeys(D);
		ApplyViewRequest(D);
	}
	if (Cam)
	{
		UpdateCamera(D, DeltaTime);
	}
}

void AZanePlayerController::SendKeys(AArenaDirector* D)
{
	static const FForwarded Keys[] = {
		{EKeys::One, 49}, {EKeys::Two, 50}, {EKeys::Three, 51},
		{EKeys::Home, 268}, {EKeys::PageUp, 266}, {EKeys::PageDown, 267},
		{EKeys::Insert, 260}, {EKeys::Delete, 261},
		{EKeys::Escape, 80}, {EKeys::N, 78},
	};
	for (const FForwarded& K : Keys)
	{
		if (WasInputKeyJustPressed(K.Key))
		{
			D->SendKey(K.Code);
		}
	}
	if (View == EView::Fly)
	{
		D->SendInput(0.f, 0.f, 0.f, 0u);         // W A S D fly the camera instead
		return;
	}
	const float Drive = Held(this, EKeys::W, EKeys::Up) - Held(this, EKeys::S, EKeys::Down);
	const float Steer = Held(this, EKeys::A, EKeys::Left) - Held(this, EKeys::D, EKeys::Right);
	const float Bucket = Held(this, EKeys::R, EKeys::R) - Held(this, EKeys::F, EKeys::F);
	const uint32 Flags = (IsInputKeyDown(EKeys::SpaceBar) ? 1u : 0u)
		| (Held(this, EKeys::LeftShift, EKeys::RightShift) > 0.f ? 2u : 0u);
	D->SendInput(Drive, Steer, Bucket, Flags);
}

void AZanePlayerController::HandleViewKeys()
{
	if (WasInputKeyJustPressed(EKeys::V))
	{
		switch (View)
		{
		case EView::Chase: View = EView::ChaseFar; break;
		case EView::ChaseFar: View = EView::Webcam; break;
		case EView::Webcam: View = EView::Overview; break;
		default: View = EView::Chase; break;
		}
		bPinnedLook = false;
	}
	if (WasInputKeyJustPressed(EKeys::F4) && Cam)
	{
		if (View == EView::Fly)
		{
			View = EView::Chase;
		}
		else
		{
			View = EView::Fly;
			FlyPos = Cam->GetActorLocation();            // carry on from here
			FlyRot = Cam->GetActorRotation();
		}
	}
	AZaneHUD* Hud = Cast<AZaneHUD>(GetHUD());
	if (Hud && WasInputKeyJustPressed(EKeys::H))
	{
		Hud->bShowPanel = !Hud->bShowPanel;
	}
	if (Hud && WasInputKeyJustPressed(EKeys::F1))
	{
		Hud->bShowHelp = !Hud->bShowHelp;
	}
}

void AZanePlayerController::ApplyViewRequest(AArenaDirector* D)
{
	float Yaw = 0.f, Pitch = 0.f, Distance = 0.f;
	const uint32 Request = D->GetViewRequest(Yaw, Pitch, Distance);
	if (Request == 0 || Request == LastViewRequest)
	{
		return;
	}
	LastViewRequest = Request;
	switch (Request & 0xFFu)
	{
	case 1:
		View = EView::Chase;
		LookYaw = FMath::IsNaN(Yaw) ? LookYaw : Yaw;
		LookPitch = FMath::IsNaN(Pitch) ? LookPitch : Pitch - ChasePitch[0];
		ChaseDistance[0] = FMath::IsNaN(Distance) ? ChaseDistance[0] : Distance;
		bPinnedLook = true;
		bSmoothInit = false;
		break;
	case 2:
		View = EView::Overview;
		OverviewYaw = FMath::IsNaN(Yaw) ? OverviewYaw : Yaw;
		OverviewPitch = FMath::IsNaN(Pitch) ? OverviewPitch : Pitch;
		OverviewDistance = FMath::IsNaN(Distance) ? OverviewDistance : Distance;
		break;
	case 3:
		View = EView::Webcam;
		break;
	case 4:
		View = EView::Fly;
		break;
	default:
		break;
	}
}

void AZanePlayerController::UpdateCamera(AArenaDirector* D, float DeltaTime)
{
	float MX = 0.f, MY = 0.f;
	GetInputMouseDelta(MX, MY);
	const bool bMoved = FMath::Abs(MX) + FMath::Abs(MY) > 0.01f;
	SinceMouse = bMoved ? 0.f : SinceMouse + DeltaTime;
	if (bMoved)
	{
		bPinnedLook = false;
	}
	float Wheel = 0.f;
	if (WasInputKeyJustPressed(EKeys::MouseScrollUp))
	{
		Wheel -= 1.f;
	}
	if (WasInputKeyJustPressed(EKeys::MouseScrollDown))
	{
		Wheel += 1.f;
	}
	float T[ZaneTelemetry::Count] = {};
	const float Speed = (D && D->GetTelemetry(T)) ? T[ZaneTelemetry::Speed] : 0.f;

	FVector Loc = FVector::ZeroVector;
	FRotator Rot = FRotator::ZeroRotator;
	float Fov = 64.f;
	switch (View)
	{
	case EView::Chase:
	case EView::ChaseFar:
	{
		const int32 k = View == EView::ChaseFar ? 1 : 0;
		const FVector Rover = D ? D->GetRoverLocation() : FVector::ZeroVector;
		const float Heading = D ? float(D->GetRoverRotation().Rotator().Yaw) : 0.f;
		if (!bSmoothInit)
		{
			SmoothFocus = Rover;
			SmoothHeading = Heading;
			bSmoothInit = true;
		}
		// the camera trails the rover a little, as a chase camera does
		SmoothFocus = FMath::Lerp(SmoothFocus, Rover, 1.f - FMath::Exp(-DeltaTime * 8.f));
		SmoothHeading += FMath::FindDeltaAngleDegrees(SmoothHeading, Heading) * (1.f - FMath::Exp(-DeltaTime * 3.f));
		LookYaw = FRotator::NormalizeAxis(LookYaw + MX * 1.2f);
		LookPitch = FMath::Clamp(LookPitch + MY * 1.2f, -70.f - ChasePitch[k], -1.f - ChasePitch[k]);
		// drive on without touching the mouse and the view swings back behind
		if (!bPinnedLook && SinceMouse > 1.5f && FMath::Abs(Speed) > 0.1f)
		{
			const float Ease = 1.f - FMath::Exp(-DeltaTime * 1.8f);
			LookYaw -= LookYaw * Ease;
			LookPitch -= LookPitch * Ease;
		}
		ChaseDistance[k] = FMath::Clamp(ChaseDistance[k] * FMath::Pow(1.12f, Wheel), 45.f, 900.f);
		const float Behind = IsInputKeyDown(EKeys::C) ? 180.f : 0.f;
		Rot = FRotator(ChasePitch[k] + LookPitch, SmoothHeading + LookYaw + Behind, 0.f);
		const FVector Focus = SmoothFocus + FVector(0.0, 0.0, 15.0);
		Loc = Focus - Rot.Vector() * ChaseDistance[k];
		if (D)
		{
			// outside the arena the camera would look through the glass and
			// its top rail: lift it to see over the wall instead
			const FVector C = D->GetArenaCentre();
			const bool bOutside = FMath::Abs(Loc.X - C.X) > C.X - 5.0 || FMath::Abs(Loc.Y - C.Y) > -C.Y - 5.0;
			if (bOutside && Loc.Z < 90.0)
			{
				Loc.Z = 90.0;
				Rot = (Focus - Loc).Rotation();
			}
		}
		// a touch wider as it picks up speed
		Fov = 62.f + 8.f * FMath::Clamp(FMath::Abs(Speed) / 1.1f, 0.f, 1.f);
		break;
	}
	case EView::Overview:
	{
		OverviewYaw += MX * 1.0f;
		OverviewPitch = FMath::Clamp(OverviewPitch + MY * 1.0f, -89.f, -5.f);
		OverviewDistance = FMath::Clamp(OverviewDistance * FMath::Pow(1.12f, Wheel), 150.f, 4000.f);
		const FVector Centre = D ? D->GetArenaCentre() : FVector::ZeroVector;
		Rot = FRotator(OverviewPitch, OverviewYaw, 0.f);
		Loc = Centre - Rot.Vector() * OverviewDistance;
		Fov = 60.f;
		break;
	}
	case EView::Webcam:
	{
		FVector P = FVector::ZeroVector, F = FVector::ForwardVector, U = FVector::UpVector;
		float Fovy = 50.f;
		if (D)
		{
			D->GetWebcam(P, F, U, Fovy);
		}
		Loc = P;
		Rot = FRotationMatrix::MakeFromXZ(F, U).Rotator();
		int32 SX = 16, SY = 9;
		GetViewportSize(SX, SY);
		const float Aspect = SY > 0 ? float(SX) / float(SY) : 16.f / 9.f;
		// MuJoCo's fovy is vertical; Unreal's field of view is horizontal
		Fov = FMath::RadiansToDegrees(2.f * FMath::Atan(FMath::Tan(FMath::DegreesToRadians(Fovy) / 2.f) * Aspect));
		SmoothFov = Fov;
		break;
	}
	case EView::Fly:
	{
		FlyRot.Yaw += MX * 1.0f;
		FlyRot.Pitch = FMath::Clamp(FlyRot.Pitch + MY * 1.0f, -89.0, 89.0);
		const float Step = (IsInputKeyDown(EKeys::LeftShift) ? 1200.f : 300.f) * DeltaTime;
		const FRotationMatrix M(FlyRot);
		FVector Move = M.GetUnitAxis(EAxis::X) * (Held(this, EKeys::W, EKeys::W) - Held(this, EKeys::S, EKeys::S));
		Move += M.GetUnitAxis(EAxis::Y) * (Held(this, EKeys::D, EKeys::D) - Held(this, EKeys::A, EKeys::A));
		Move += FVector::UpVector * (Held(this, EKeys::E, EKeys::E) - Held(this, EKeys::Q, EKeys::Q));
		FlyPos += Move * Step;
		Loc = FlyPos;
		Rot = FlyRot;
		Fov = 70.f;
		break;
	}
	}
	if (View != EView::Webcam)
	{
		SmoothFov += (Fov - SmoothFov) * (1.f - FMath::Exp(-DeltaTime * 4.f));
		Fov = SmoothFov;
	}
	Cam->SetActorLocationAndRotation(Loc, Rot);
	Cam->GetCameraComponent()->SetFieldOfView(Fov);
}
