import { useCallback, useEffect, useState } from "react";

import { api, ApiError, watchOutage, type Game, type Outage } from "./api";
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

// Shown over the page while the server is unreachable or failing. When the game is hosted,
// that is almost always because the free GPU credits ran out.
function Paused({ outage }: { outage: Outage }) {
  const { t } = useI18n();
  const [checking, setChecking] = useState(false);
  const retry = () => {
    setChecking(true);
    api
      .health()
      .catch(() => undefined)
      .finally(() => setChecking(false));
  };
  return (
    <div className="paused" role="alertdialog" aria-modal="true" aria-labelledby="paused-title">
      <div className="panel">
        <h2 id="paused-title">{t("pausedTitle")}</h2>
        <p>{t("pausedBody")}</p>
        {outage.detail && <p className="muted small">{outage.detail}</p>}
        <button className="primary" onClick={retry} disabled={checking}>
          {checking ? t("pausedChecking") : t("pausedRetry")}
        </button>
      </div>
    </div>
  );
}

export function App() {
  const [outage, setOutage] = useState<Outage | null>(null);
  useEffect(() => watchOutage(setOutage), []);
  return (
    <>
      <Screens />
      {outage && <Paused outage={outage} />}
    </>
  );
}

function Screens() {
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
