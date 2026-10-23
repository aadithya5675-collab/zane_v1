#include "ZaneGameMode.h"

#include "ArenaDirector.h"
#include "Engine/World.h"
#include "ZaneHUD.h"
#include "ZanePlayerController.h"

AZaneGameMode::AZaneGameMode()
{
	PlayerControllerClass = AZanePlayerController::StaticClass();
	HUDClass = AZaneHUD::StaticClass();
	DefaultPawnClass = nullptr;
}

void AZaneGameMode::StartPlay()
{
	FActorSpawnParameters Params;
	Params.Name = TEXT("ArenaDirector");
	Director = GetWorld()->SpawnActor<AArenaDirector>(AArenaDirector::StaticClass(), FTransform::Identity, Params);
	Super::StartPlay();
}
