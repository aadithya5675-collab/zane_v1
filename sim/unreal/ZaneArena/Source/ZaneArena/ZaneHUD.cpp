#include "ZaneHUD.h"

#include "ArenaDirector.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/Font.h"
#include "EngineUtils.h"
#include "ZaneLink.h"
#include "ZanePlayerController.h"

namespace
{
	const FLinearColor ColPanel(0.01f, 0.012f, 0.02f, 0.55f);
	const FLinearColor ColDim(0.62f, 0.68f, 0.75f);
	const FLinearColor ColForward(0.30f, 0.85f, 0.45f);
	const FLinearColor ColReverse(1.0f, 0.62f, 0.15f);
	const FLinearColor ColAlarm(1.0f, 0.30f, 0.25f);

	// driver.py MODES
	const TCHAR* ModeLabel[] = {TEXT("N"), TEXT("D"), TEXT("BRAKE"), TEXT("R"), TEXT("HANDBRAKE"), TEXT("PAUSED")};
}

void AZaneHUD::Bar(float X, float Y, float W, float H, float Fill, const FLinearColor& Colour)
{
	DrawRect(FLinearColor(1.f, 1.f, 1.f, 0.12f), X, Y, W, H);
	DrawRect(Colour, X, Y, W * FMath::Clamp(Fill, 0.f, 1.f), H);
}

void AZaneHUD::DrawHUD()
{
	Super::DrawHUD();
	if (!Canvas)
	{
		return;
	}
	if (!CachedDirector.IsValid())
	{
		for (TActorIterator<AArenaDirector> It(GetWorld()); It; ++It)
		{
			CachedDirector = *It;
			break;
		}
	}
	AArenaDirector* D = CachedDirector.Get();
	UFont* Font = GEngine->GetMediumFont();
	UFont* Small = GEngine->GetSmallFont();
	const float S = FMath::Max(0.8f, Canvas->ClipY / 1080.f);
	const float Dt = GetWorld()->GetDeltaSeconds();
	if (Dt > 0.f)
	{
		Fps = Fps > 0.f ? FMath::Lerp(Fps, 1.f / Dt, 0.05f) : 1.f / Dt;
	}

	float T[ZaneTelemetry::Count] = {};
	if (!D || !D->GetTelemetry(T))
	{
		const FString Msg = (D && D->HasScene())
			? TEXT("The simulator has stopped.  Start it again:  python sim/view_unreal.py --no-launch")
			: TEXT("Waiting for the simulator:  python sim/view_unreal.py --no-launch");
		float W = 0.f, H = 0.f;
		GetTextSize(Msg, W, H, Font, S);
		const float X = (Canvas->ClipX - W) / 2.f, Y = Canvas->ClipY * 0.45f;
		DrawRect(FLinearColor(0.f, 0.f, 0.f, 0.6f), X - 18.f * S, Y - 10.f * S, W + 36.f * S, H + 20.f * S);
		DrawText(Msg, FLinearColor::White, X, Y, Font, S);
		return;
	}

	DrawGauges(T, S);
	// the controls card shows for the first 25 s, and on F1
	HelpTimer += Dt;
	if (bShowHelp && HelpTimer > 25.f)
	{
		bShowHelp = false;
		HelpTimer = -1e9f;                         // stays off until asked for
	}
	if (bShowHelp)
	{
		DrawHelp(S);
	}
	if (bShowPanel)
	{
		DrawPanel(D, S);
	}

	const AZanePlayerController* PC = Cast<AZanePlayerController>(GetOwningPlayerController());
	const FString Footer = FString::Printf(TEXT("%.0f fps   %.2fx real time   camera: %s   |   F1 controls   V camera   H details"),
		Fps, T[ZaneTelemetry::SimRate], PC ? AZanePlayerController::ViewName(PC->GetView()) : TEXT(""));
	float W = 0.f, H = 0.f;
	GetTextSize(Footer, W, H, Small, S);
	DrawText(Footer, FLinearColor(0.85f, 0.85f, 0.85f, 0.9f), 16.f * S, Canvas->ClipY - H - 12.f * S, Small, S);
}

void AZaneHUD::DrawGauges(const float* T, float S)
{
	using namespace ZaneTelemetry;
	UFont* Big = GEngine->GetLargeFont();
	UFont* Font = GEngine->GetMediumFont();
	UFont* Small = GEngine->GetSmallFont();
	const float W = 380.f * S, H = 178.f * S;
	const float X0 = Canvas->ClipX - W - 24.f * S, Y0 = Canvas->ClipY - H - 44.f * S;
	DrawRect(ColPanel, X0, Y0, W, H);

	// speed, big, and the drive state beside it
	const int32 DriveMode = FMath::Clamp(int32(T[Mode]), 0, 5);
	DrawText(FString::Printf(TEXT("%.2f"), FMath::Abs(T[Speed])), FLinearColor::White,
		X0 + 18.f * S, Y0 + 8.f * S, Big, 2.1f * S);
	DrawText(TEXT("m/s"), ColDim, X0 + 150.f * S, Y0 + 40.f * S, Font, S);
	const FLinearColor ModeColour = DriveMode == 1 ? ColForward : DriveMode == 3 ? ColReverse
		: (DriveMode == 2 || DriveMode == 4) ? ColAlarm : ColDim;
	DrawText(ModeLabel[DriveMode], ModeColour, X0 + 18.f * S, Y0 + 74.f * S, Font, 1.25f * S);

	// each side's demand (-1..1) as a bar from the centre line, and its PWM
	const float BX = X0 + 214.f * S, BY = Y0 + 16.f * S, BH = 96.f * S, BW = 20.f * S;
	for (int32 Side = 0; Side < 2; ++Side)
	{
		const float Demand = FMath::Clamp(T[Side == 0 ? Left : Right], -1.f, 1.f);
		const float X = BX + Side * 58.f * S;
		const float Mid = BY + BH / 2.f;
		DrawRect(FLinearColor(1.f, 1.f, 1.f, 0.12f), X, BY, BW, BH);
		DrawRect(FLinearColor(1.f, 1.f, 1.f, 0.5f), X - 3.f * S, Mid, BW + 6.f * S, 1.5f * S);
		const float Len = FMath::Abs(Demand) * BH / 2.f;
		DrawRect(Demand >= 0.f ? ColForward : ColReverse, X, Demand >= 0.f ? Mid - Len : Mid, BW, Len);
		DrawText(Side == 0 ? TEXT("L") : TEXT("R"), ColDim, X + 5.f * S, BY + BH + 2.f * S, Small, S);
		DrawText(FString::Printf(TEXT("%.2f%%"), T[Side == 0 ? DutyLeft : DutyRight]), ColDim,
			X - 8.f * S, BY + BH + 16.f * S, Small, S);
	}

	// bucket and payload against the 1 kg design load
	const float Row = Y0 + 112.f * S;
	DrawText(FString::Printf(TEXT("bucket %+.0f°   %.2f kg"), T[BucketDeg], T[PayloadKg]),
		FLinearColor::White, X0 + 18.f * S, Row, Small, 1.05f * S);
	Bar(X0 + 18.f * S, Row + 20.f * S, 170.f * S, 6.f * S, T[PayloadKg] / 1.0f,
		T[PayloadKg] >= 0.95f ? ColForward : FLinearColor(0.85f, 0.78f, 0.6f));

	// battery
	const float Charge = FMath::Clamp(T[Soc], 0.f, 1.f);
	DrawText(FString::Printf(TEXT("%.1f V   %.1f A   %.0f%%   %.2f Wh"), T[Volts], T[Amps], Charge * 100.f, T[Wh]),
		FLinearColor::White, X0 + 18.f * S, Row + 34.f * S, Small, 1.05f * S);
	Bar(X0 + 18.f * S, Row + 54.f * S, W - 36.f * S, 5.f * S, Charge, Charge > 0.25f ? ColForward : ColAlarm);
}

void AZaneHUD::DrawHelp(float S)
{
	static const TCHAR* Lines[][2] = {
		{TEXT("W / S"), TEXT("throttle  (S brakes, then reverses)")},
		{TEXT("A / D"), TEXT("steer  (standing still: pivot)")},
		{TEXT("Shift"), TEXT("precise: half throttle")},
		{TEXT("Space"), TEXT("handbrake")},
		{TEXT("R / F"), TEXT("curl / tip the bucket")},
		{TEXT("1 2 3"), TEXT("bucket: dig / carry / dump")},
		{TEXT("mouse"), TEXT("look around    wheel: zoom")},
		{TEXT("V"), TEXT("camera: chase, far, webcam, overview")},
		{TEXT("C"), TEXT("look behind     F4: free fly")},
		{TEXT("Esc"), TEXT("pause    N: new arena    F10: quit")},
		{TEXT("H / F1"), TEXT("details / this card")},
	};
	UFont* Small = GEngine->GetSmallFont();
	const float Step = 21.f * S, W = 370.f * S;
	const float H = Step * UE_ARRAY_COUNT(Lines) + 44.f * S;
	const float X0 = Canvas->ClipX - W - 24.f * S, Y0 = 24.f * S;
	DrawRect(ColPanel, X0, Y0, W, H);
	DrawText(TEXT("CONTROLS"), ColForward, X0 + 16.f * S, Y0 + 10.f * S, Small, 1.1f * S);
	for (int32 i = 0; i < UE_ARRAY_COUNT(Lines); ++i)
	{
		const float Y = Y0 + 36.f * S + i * Step;
		DrawText(Lines[i][0], FLinearColor::White, X0 + 16.f * S, Y, Small, 1.05f * S);
		DrawText(Lines[i][1], ColDim, X0 + 96.f * S, Y, Small, 1.05f * S);
	}
}

void AZaneHUD::DrawPanel(AArenaDirector* D, float S)
{
	UFont* Font = GEngine->GetSmallFont();
	TArray<FString> Lines;
	D->GetHudText().ParseIntoArrayLines(Lines);
	TArray<FString> Labels, Values;
	float LabelW = 0.f, ValueW = 0.f, LineH = 0.f;
	for (const FString& Line : Lines)
	{
		FString L, V;
		if (!Line.Split(TEXT("\t"), &L, &V))
		{
			L = Line;
		}
		float W = 0.f, H = 0.f;
		GetTextSize(L, W, H, Font, 1.1f * S);
		LabelW = FMath::Max(LabelW, W);
		LineH = FMath::Max(LineH, H);
		GetTextSize(V, W, H, Font, 1.1f * S);
		ValueW = FMath::Max(ValueW, W);
		Labels.Add(L);
		Values.Add(V);
	}
	const float Pad = 12.f * S, Gap = 16.f * S, Step = LineH * 1.15f;
	const float X0 = 20.f * S, Y0 = 20.f * S;
	DrawRect(ColPanel, X0, Y0, LabelW + Gap + ValueW + 2.f * Pad, Step * Labels.Num() + 2.f * Pad);
	for (int32 i = 0; i < Labels.Num(); ++i)
	{
		const float Y = Y0 + Pad + i * Step;
		DrawText(Labels[i], ColDim, X0 + Pad, Y, Font, 1.1f * S);
		DrawText(Values[i], FLinearColor::White, X0 + Pad + LabelW + Gap, Y, Font, 1.1f * S);
	}
}
