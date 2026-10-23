#pragma once

#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "ZaneGameMode.generated.h"

class AArenaDirector;

/** No pawn: the player is a camera; the director holds the world. */
UCLASS()
class ZANEARENA_API AZaneGameMode : public AGameModeBase
{
	GENERATED_BODY()

public:
	AZaneGameMode();
	virtual void StartPlay() override;

	AArenaDirector* GetDirector() const { return Director; }

private:
	UPROPERTY() TObjectPtr<AArenaDirector> Director;
};
