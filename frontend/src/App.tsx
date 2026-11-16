import { useCallback, useEffect, useState } from "react";

import { api, ApiError, type Game } from "./api";
import { GameScreen } from "./Game";
import { useI18n } from "./i18n";
import { Menu } from "./Menu";

const SAVED_GAME = "detectivia.game";

function remembered(): string | null {
  // A link ending in #game=<id> opens that game.
  const linked = /^#game=([\w-]+)$/.exec(window.location.hash);
  if (linked) return linked[1];
  try {
    return localStorage.getItem(SAVED_GAME);
  } catch {
    return null;
  }
}

function remember(id: string | null): void {
  try {
    if (id) localStorage.setItem(SAVED_GAME, id);
    else localStorage.removeItem(SAVED_GAME);
  } catch {
    // private window: the game just won't survive a reload
  }
}

export function App() {
  const { t } = useI18n();
  const [game, setGame] = useState<Game | null>(null);
  const [resuming, setResuming] = useState(() => remembered() !== null);

  // A reload comes back to the game in progress, if the server still has it.
  useEffect(() => {
    const id = remembered();
    if (!id) return;
    api
      .game(id)
      .then(setGame)
      .catch((e: unknown) => {
        if (e instanceof ApiError && e.status === 404) remember(null);
      })
      .finally(() => setResuming(false));
  }, []);

  const open = useCallback((g: Game) => {
    remember(g.id);
    setGame(g);
  }, []);

  const leave = useCallback(() => {
    remember(null);
    setGame(null);
  }, []);

  if (resuming) return <p className="loading">{t("loading")}</p>;
  if (game) return <GameScreen game={game} onChange={setGame} onLeave={leave} />;
  return <Menu onPlay={open} />;
}
