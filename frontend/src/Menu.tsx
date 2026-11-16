import { useCallback, useEffect, useRef, useState } from "react";

import { api, type CaseCard, type Game, type Generation } from "./api";
import { LanguagePicker, languageName, type Translate, useI18n } from "./i18n";

// What the generator reports it is writing, in the player's words.
function stageLabel(stage: string, t: Translate): string {
  if (stage.startsWith("knowledge of ")) return t("stage_knowledge", { name: stage.slice(13) });
  if (stage.startsWith("review")) return t("stage_review");
  if (stage.startsWith("repair")) return t("stage_repair");
  const known = ["starting", "premise", "cast", "truth", "timeline", "clues"] as const;
  const found = known.find((k) => k === stage);
  return found ? t(`stage_${found}`) : stage;
}

function clock(seconds: number): string {
  const s = Math.floor(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export function Menu({ onPlay }: { onPlay: (game: Game) => void }) {
  const { t, lang } = useI18n();
  const say = (e: Error) => setError(e.message || t("serverDown"));
  const [cases, setCases] = useState<CaseCard[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [opening, setOpening] = useState<string | null>(null);
  const [generation, setGeneration] = useState<Generation | null>(null);
  const [theme, setTheme] = useState("");
  const seenDone = useRef<string | null>(null);

  const loadCases = useCallback(() => {
    api
      .cases()
      .then((list) => {
        setCases(list);
        setError(null);
      })
      .catch((e: Error) => setError(e.message || t("serverDown")));
  }, [t]);

  useEffect(() => {
    loadCases();
    api
      .generation()
      .then(setGeneration)
      .catch(() => undefined);
  }, [loadCases]);

  // While a case is being written, ask how it is going every two seconds.
  const running = generation?.state === "running";
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => {
      api
        .generation()
        .then(setGeneration)
        .catch(() => undefined);
    }, 2000);
    return () => clearInterval(timer);
  }, [running]);

  // A finished case appears in the list.
  useEffect(() => {
    if (generation?.state === "done" && generation.case_id !== seenDone.current) {
      seenDone.current = generation.case_id;
      loadCases();
    }
  }, [generation, loadCases]);

  const play = (caseId: string) => {
    setOpening(caseId);
    api
      .start(caseId)
      .then(onPlay)
      .catch((e: Error) => {
        say(e);
        setOpening(null);
      });
  };

  const generate = () => {
    api
      .generate(theme, lang)
      .then(setGeneration)
      .catch(say);
  };

  return (
    <main className="menu">
      <header className="menu-head">
        <div>
          <p className="eyebrow">{t("tagline")}</p>
          <h1>DetectivIA</h1>
        </div>
        <LanguagePicker />
      </header>

      {error && (
        <p className="banner" role="alert">
          {error}
        </p>
      )}

      <section className="panel new-case" aria-labelledby="new-case-title">
        <div>
          <h2 id="new-case-title">{t("newCase")}</h2>
          <p className="muted">
            {t("newCaseHelp")} {t("newCaseLanguage")}
          </p>
        </div>

        {running && generation ? (
          <div className="progress" role="status">
            <div className="spinner" aria-hidden="true" />
            <div>
              <strong>{stageLabel(generation.stage, t)}…</strong>
              <p className="muted">
                {t("soFar", { time: clock(generation.seconds) })}
                {generation.attempt > 1 &&
                  t("attempt", { n: generation.attempt, total: generation.attempts })}
                . {t("slowWhileWriting")}
              </p>
            </div>
          </div>
        ) : (
          <form
            className="new-case-form"
            onSubmit={(e) => {
              e.preventDefault();
              generate();
            }}
          >
            <label htmlFor="theme">{t("themeLabel")}</label>
            <div className="row">
              <input
                id="theme"
                value={theme}
                onChange={(e) => setTheme(e.target.value)}
                placeholder={t("themePlaceholder")}
                maxLength={200}
              />
              <button className="primary" type="submit">
                {t("writeIt")}
              </button>
            </div>
          </form>
        )}

        {generation?.state === "done" && generation.case_id && (
          <div className="notice good">
            <span>
              <strong>{generation.title}</strong> {t("ready")}
            </span>
            <button
              className="primary"
              disabled={opening !== null}
              onClick={() => play(generation.case_id!)}
            >
              {t("playIt")}
            </button>
          </div>
        )}
        {generation?.state === "failed" && (
          <p className="notice bad" role="alert">
            {t("couldNotWrite")} {generation.message}
          </p>
        )}
      </section>

      <section aria-labelledby="cases-title">
        <h2 id="cases-title">{t("cases")}</h2>
        {cases === null && !error && <p className="muted">{t("lookingForCases")}</p>}
        {cases?.length === 0 && <p className="muted">{t("noCases")}</p>}
        <ul className="case-list">
          {cases?.map((c) => ({ ...c, language: c.language ?? "en" })).map((c) => (
            <li key={c.id} className="panel case-card">
              <div className="case-card-text">
                <h3>{c.title}</h3>
                <p className="case-meta">
                  {c.place} · {c.era}
                </p>
                <p>{c.synopsis}</p>
                <p className="tags">
                  <span className="tag">{t("suspects", { n: c.suspects })}</span>
                  <span className="tag">{t("people", { n: c.people })}</span>
                  <span className="tag">{languageName(c.language, lang)}</span>
                  <span className="tag">
                    {c.origin === "generated" ? t("generated") : t("handWritten")}
                  </span>
                  {c.played && <span className="tag done">{t("played")}</span>}
                </p>
                {c.language !== lang && (
                  <p className="muted">
                    {t("otherLanguage", { language: languageName(c.language, lang) })}
                  </p>
                )}
              </div>
              <button
                className={c.played ? "" : "primary"}
                disabled={opening !== null}
                onClick={() => play(c.id)}
              >
                {opening === c.id ? t("opening") : c.played ? t("playAgain") : t("play")}
              </button>
            </li>
          ))}
        </ul>
      </section>
    </main>
  );
}
