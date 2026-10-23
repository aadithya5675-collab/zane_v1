#pragma once

#include "CoreMinimal.h"
#include "GameFramework/PlayerController.h"
#include "ZanePlayerController.generated.h"

class AArenaDirector;
class ACameraActor;

/**
 * GTA-style: the held keys go to the simulator every frame (W/S drive,
 * A/D steer, R/F bucket, Space handbrake, Shift precise; the arrows too),
 * the mouse looks around, and the chase camera swings back behind the rover
 * once you drive on. V cycles chase / far chase / webcam / overview, C looks
 * back, F4 flies free, Esc pauses, F10 quits.
 */
UCLASS()
class ZANEARENA_API AZanePlayerController : public APlayerController
{
	GENERATED_BODY()

public:
	AZanePlayerController();
	virtual void BeginPlay() override;
	virtual void PlayerTick(float DeltaTime) override;

	enum class EView : uint8 { Chase, ChaseFar, Webcam, Overview, Fly };
	EView GetView() const { return View; }
	static const TCHAR* ViewName(EView V);

private:
	AArenaDirector* Director();
	void SendKeys(AArenaDirector* D);
	void HandleViewKeys();
	void ApplyViewRequest(AArenaDirector* D);
	void UpdateCamera(AArenaDirector* D, float DeltaTime);

	UPROPERTY() TObjectPtr<ACameraActor> Cam;
	TWeakObjectPtr<AArenaDirector> CachedDirector;
	EView View = EView::Chase;
	uint32 LastViewRequest = 0;

	// the chase camera: where it sits for each distance, plus what the mouse
	// has added, which eases away once the rover drives on
	float ChaseDistance[2] = {150.f, 320.f};
	float ChasePitch[2] = {-14.f, -22.f};
	float LookYaw = 0.f;
	float LookPitch = 0.f;
	float SinceMouse = 10.f;
	bool bPinnedLook = false;          // a scripted view holds until the mouse moves
	FVector SmoothFocus = FVector::ZeroVector;
	float SmoothHeading = 0.f;
	float SmoothFov = 64.f;
	bool bSmoothInit = false;

	float OverviewYaw = -90.f;
	float OverviewPitch = -48.f;
	float OverviewDistance = 1150.f;

	FVector FlyPos = FVector(-250.0, 350.0, 250.0);
	FRotator FlyRot = FRotator(-25.0, -40.0, 0.0);
};
