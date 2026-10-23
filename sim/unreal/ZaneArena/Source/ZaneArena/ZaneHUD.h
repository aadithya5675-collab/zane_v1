#pragma once

#include "CoreMinimal.h"
#include "GameFramework/HUD.h"
#include "ZaneHUD.generated.h"

class AArenaDirector;
class UFont;

/**
 * A gauge cluster (speed, the drive state, each side's throttle and PWM,
 * battery, bucket and payload), the controls card (F1) and the simulator's
 * detail panel (H).
 */
UCLASS()
class ZANEARENA_API AZaneHUD : public AHUD
{
	GENERATED_BODY()

public:
	virtual void DrawHUD() override;

	bool bShowPanel = false;
	bool bShowHelp = true;

private:
	void DrawGauges(const float* T, float S);
	void DrawHelp(float S);
	void DrawPanel(AArenaDirector* D, float S);
	void Bar(float X, float Y, float W, float H, float Fill, const FLinearColor& Colour);

	TWeakObjectPtr<AArenaDirector> CachedDirector;
	float Fps = 0.f;
	float HelpTimer = 0.f;
};
