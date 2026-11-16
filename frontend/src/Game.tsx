import { useEffect, useMemo, useRef, useState } from "react";

import { api, type Clue, type Game, type Person, type Result } from "./api";
import { LanguagePicker, starters, useI18n } from "./i18n";

type Tab = "people" | "talk" | "evidence";

interface Props {
  game: Game;
  onChange: (game: Game) => void;
  onLeave: () => void;
}

const AVATAR_HUES = [28, 200, 340, 150, 265, 85, 0];

const TITLES = /^(dr|mr|mrs|ms|miss|sir|lord|lady|brother|sister|father|mother|chef|captain|professor|inspector|madame|monsieur|don|doña)\.?$/i;

function initials(name: string): string {
  // "Dr. Julian Hale" is JH, and a nickname in quotes is not a name.
  const all = name.replace(/['"‘“].*?['"’”]/g, "").split(/\s+/).filter(Boolean);
  const untitled = all.filter((w) => !TITLES.test(w));
  const words = untitled.length ? untitled : all;
  return ((words[0]?.[0] ?? "") + (words.length > 1 ? words[words.length - 1][0] : "")).toUpperCase();
}

function Avatar({ person, index }: { person: Person; index: number }) {
  const hue = AVATAR_HUES[index % AVATAR_HUES.length];
  return (
    <span className="avatar" style={{ background: `hsl(${hue} 35% 32%)` }} aria-hidden="true">
      {initials(person.name)}
    </span>
  );
}

function Meter({ label, value }: { label: string; value: number }) {
  const { t: tr } = useI18n();
  return (
    <div className="meter" title={tr("outOf100", { label, n: Math.round(value * 100) })}>
      <span>{label}</span>
      <div className="meter-track">
        <div className="meter-fill" style={{ width: `${Math.round(value * 100)}%` }} />
      </div>
    </div>
  );
}

export function GameScreen({ game, onChange, onLeave }: Props) {
  const { t: tr, loose } = useI18n();
  // Coming back to a game opens the conversation that was going on.
  const talkedTo = game.people.find((p) => p.turns.length > 0)?.id ?? null;
  const [personId, setPersonId] = useState<string | null>(talkedTo);
  const [tab, setTab] = useState<Tab>(talkedTo ? "talk" : "people");
  const [text, setText] = useState("");
  const [showing, setShowing] = useState<string[]>([]);
  const [pending, setPending] = useState<{ person: string; text: string } | null>(null);
  const [notice, setNotice] = useState<{ kind: "good" | "plain" | "bad"; text: string } | null>(
    null,
  );
  const [accusing, setAccusing] = useState(false);
  const [briefing, setBriefing] = useState(game.people.every((p) => p.turns.length === 0));
  const [openClue, setOpenClue] = useState<string | null>(null);
  const threadEnd = useRef<HTMLDivElement>(null);

  const person = game.people.find((p) => p.id === personId) ?? null;
  const over = game.result !== null;
  const busy = pending !== null;

  useEffect(() => {
    threadEnd.current?.scrollIntoView({ block: "end" });
  }, [personId, person?.turns.length, pending]);

  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(null), 6000);
    return () => clearTimeout(timer);
  }, [notice]);

  const fail = (e: unknown) =>
    setNotice({ kind: "bad", text: e instanceof Error ? e.message || tr("serverDown") : tr("somethingWrong") });

  const choose = (id: string) => {
    setPersonId(id);
    setTab("talk");
  };

  const search = (placeId: string, name: string) => {
    api
      .search(game.id, placeId)
      .then(({ found, game: next }) => {
        onChange(next);
        setNotice(
          found.length
            ? {
                kind: "good",
                text: tr("found", { place: name, names: found.map((c) => c.name).join(", ") }),
              }
            : { kind: "plain", text: tr("foundNothing", { place: name }) },
        );
      })
      .catch(fail);
  };

  // ``ready`` is a suggested opening line, said as it is.
  const say = (ready?: string) => {
    if (!person || busy || over) return;
    const line = (ready ?? text).trim();
    if (!line && showing.length === 0) return;
    const said = line || tr("explainThis");
    const before = game.evidence.length;
    setPending({ person: person.id, text: said });
    setText("");
    api
      .talk(game.id, person.id, said, showing)
      .then((next) => {
        onChange(next);
        setShowing([]);
        const gained = next.evidence.length - before;
        const turns = next.people.find((p) => p.id === person.id)?.turns ?? [];
        const leads = turns[turns.length - 1]?.new_leads ?? [];
        const news = [];
        if (gained > 0) {
          const names = next.evidence.slice(-gained).map((c) => c.name);
          news.push(tr("newEvidence", { names: names.join(", ") }));
        }
        if (leads.length > 0) news.push(tr("newLeadNotice", { places: leads.join(", ") }));
        if (news.length > 0) setNotice({ kind: "good", text: news.join(" ") });
      })
      .catch((e: unknown) => {
        if (ready === undefined) setText(line);
        fail(e);
      })
      .finally(() => setPending(null));
  };

  const flag = (p: Person, turn: number, flagged: boolean) => {
    const note = flagged ? "" : (window.prompt(tr("flagPrompt")) ?? null);
    if (note === null) return;
    api
      .flag(game.id, p.id, turn, note || (flagged ? "" : "no sense"))
      .then(onChange)
      .catch(fail);
  };

  const toggleShow = (id: string) =>
    setShowing((ids) => (ids.includes(id) ? ids.filter((i) => i !== id) : [...ids, id]));

  return (
    <div className="game">
      <header className="game-head">
        <div>
          <h1>{game.title}</h1>
          <p className="case-meta">
            {game.place} · {game.era}
          </p>
        </div>
        <div className="row">
          <LanguagePicker />
          <button onClick={() => setBriefing(true)}>{tr("caseFile")}</button>
          {!over && (
            <button className="danger" onClick={() => setAccusing(true)} disabled={busy}>
              {tr("accuse")}
            </button>
          )}
          <button onClick={onLeave}>{over ? tr("backToCases") : tr("leave")}</button>
        </div>
      </header>

      {notice && (
        <p className={`toast ${notice.kind}`} role="status">
          {notice.text}
        </p>
      )}

      <nav className="tabs">
        {(["people", "talk", "evidence"] as Tab[]).map((t) => (
          <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
            {t === "people"
              ? tr("tabPeople")
              : t === "talk"
                ? tr("tabTalk")
                : tr("tabEvidence", { n: game.evidence.length })}
          </button>
        ))}
      </nav>

      <div className="columns">
        <aside className={`col side ${tab === "people" ? "show" : ""}`}>
          <h2>{tr("peopleTitle")}</h2>
          <ul className="people">
            {game.people.map((p, i) => (
              <li key={p.id}>
                <button
                  className={`person ${p.id === personId ? "on" : ""}`}
                  onClick={() => choose(p.id)}
                >
                  <Avatar person={p} index={i} />
                  <span className="person-text">
                    <strong>{p.name}</strong>
                    <span className="muted">{p.relationship}</span>
                  </span>
                  {p.turns.length > 0 && (
                    <span className="mood">{p.silent ? tr("silent") : loose("mood", p.emotion)}</span>
                  )}
                </button>
              </li>
            ))}
          </ul>

          <h2>{tr("placesTitle")}</h2>
          <ul className="places">
            {game.places.map((place) => (
              <li key={place.id}>
                <span className={place.searched && !place.lead ? "muted" : ""}>
                  {place.name}
                  {place.lead && <span className="lead">{tr("newLead")}</span>}
                </span>
                <button
                  className={place.lead ? "primary" : ""}
                  disabled={over}
                  onClick={() => search(place.id, place.name)}
                >
                  {place.searched ? tr("searchAgain") : tr("search")}
                </button>
              </li>
            ))}
          </ul>
        </aside>

        <section className={`col talk ${tab === "talk" ? "show" : ""}`}>
          {over && game.result ? (
            <Verdict result={game.result} onLeave={onLeave} />
          ) : !person ? (
            <div className="empty">
              <h2>{tr("whoToTalkTo")}</h2>
              <p className="muted">{tr("whoToTalkToHelp")}</p>
            </div>
          ) : (
            <>
              <div className="talk-head">
                <Avatar person={person} index={game.people.indexOf(person)} />
                <div className="person-text">
                  <strong>{person.name}</strong>
                  <span className="muted">
                    {[person.age && `${person.age}`, person.occupation, person.relationship]
                      .filter(Boolean)
                      .join(" · ")}
                  </span>
                  <span className="muted">{person.description}</span>
                </div>
                <div className="meters">
                  <Meter label={tr("trust")} value={person.trust} />
                  <Meter label={tr("fear")} value={person.fear} />
                  <Meter label={tr("suspicion")} value={person.suspicion} />
                </div>
              </div>

              <div className="thread" aria-live="polite">
                {person.turns.length === 0 && !pending && (
                  <div className="starters">
                    <p className="muted center">{tr("notSpokenYet", { name: person.name })}</p>
                    <p className="muted center">{tr("startersTitle")}</p>
                    {starters(game.language ?? "en", game.victim.name).map((line) => (
                      <button key={line} className="starter" onClick={() => say(line)}>
                        {line}
                      </button>
                    ))}
                  </div>
                )}
                {person.turns.map((t) => (
                  <div key={t.index} className="exchange">
                    <div className="bubble you">
                      {t.player}
                      {t.presented.length > 0 && (
                        <span className="shown">{tr("shown", { names: t.presented.join(", ") })}</span>
                      )}
                    </div>
                    <div className={`bubble them ${t.flagged ? "flagged" : ""}`}>
                      <span className="mood">{loose("mood", t.emotion)}</span>
                      {t.reply}
                      {t.new_clues.length > 0 && (
                        <span className="gained">
                          {tr("newEvidence", { names: t.new_clues.join(", ") })}
                        </span>
                      )}
                      {(t.new_leads ?? []).length > 0 && (
                        <span className="gained">
                          {tr("newLeadNotice", { places: (t.new_leads ?? []).join(", ") })}
                        </span>
                      )}
                      <button
                        className="flag"
                        title={t.flagged ? tr("unflagTitle") : tr("flagTitle")}
                        aria-pressed={t.flagged}
                        onClick={() => flag(person, t.index, t.flagged)}
                      >
                        {t.flagged ? tr("markedWrong") : tr("makesNoSense")}
                      </button>
                    </div>
                  </div>
                ))}
                {pending?.person === person.id && (
                  <div className="exchange">
                    <div className="bubble you">{pending.text}</div>
                    <div className="bubble them typing" role="status">
                      {tr("isThinking", { name: person.name })}
                    </div>
                  </div>
                )}
                <div ref={threadEnd} />
              </div>

              <form
                className="composer"
                onSubmit={(e) => {
                  e.preventDefault();
                  say();
                }}
              >
                {showing.length > 0 && (
                  <p className="showing">
                    {tr("showing")}{" "}
                    {showing.map((id) => (
                      <button type="button" key={id} className="chip on" onClick={() => toggleShow(id)}>
                        {game.evidence.find((c) => c.id === id)?.name} ×
                      </button>
                    ))}
                  </p>
                )}
                <div className="row">
                  <textarea
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        say();
                      }
                    }}
                    placeholder={tr("sayPlaceholder", { name: person.name })}
                    rows={2}
                    maxLength={2000}
                    disabled={busy}
                    aria-label={tr("sayPlaceholder", { name: person.name })}
                  />
                  <button className="primary" type="submit" disabled={busy}>
                    {busy ? "…" : tr("say")}
                  </button>
                </div>
                <p className="hint muted">{tr("composerHint")}</p>
              </form>
            </>
          )}
        </section>

        <aside className={`col side ${tab === "evidence" ? "show" : ""}`}>
          <h2>{tr("evidenceTitle")}</h2>
          {game.evidence.length === 0 && (
            <p className="muted">{tr("noEvidence")}</p>
          )}
          <ul className="evidence">
            {game.evidence.map((clue) => (
              <EvidenceCard
                key={clue.id}
                clue={clue}
                open={openClue === clue.id}
                onToggle={() => setOpenClue(openClue === clue.id ? null : clue.id)}
                showing={showing.includes(clue.id)}
                onShow={
                  person && !over
                    ? () => {
                        toggleShow(clue.id);
                        setTab("talk");
                      }
                    : undefined
                }
              />
            ))}
          </ul>
        </aside>
      </div>

      {briefing && <Briefing game={game} onClose={() => setBriefing(false)} />}
      {accusing && (
        <Accuse
          game={game}
          onClose={() => setAccusing(false)}
          onDone={(next) => {
            onChange(next);
            setAccusing(false);
            setTab("talk");
          }}
        />
      )}
    </div>
  );
}

function EvidenceCard(props: {
  clue: Clue;
  open: boolean;
  onToggle: () => void;
  showing: boolean;
  onShow?: () => void;
}) {
  const { clue, open, onToggle, showing, onShow } = props;
  const { t: tr } = useI18n();
  const source = clue.found_in
    ? tr("foundIn", { place: clue.found_in })
    : clue.told_by
      ? tr("toldBy", { name: clue.told_by })
      : // A server started before sources were sent as data still sends a sentence.
        ((clue as { source?: string }).source ?? "");
  return (
    <li className={`clue ${showing ? "on" : ""}`}>
      <button className="clue-head" onClick={onToggle} aria-expanded={open}>
        <strong>{clue.name}</strong>
        <span className="muted">{source}</span>
      </button>
      {open && <p>{clue.description}</p>}
      {onShow && (
        <button className={`chip ${showing ? "on" : ""}`} onClick={onShow}>
          {showing ? tr("willBeShown") : tr("show")}
        </button>
      )}
    </li>
  );
}

function Modal(props: { title: string; onClose: () => void; children: React.ReactNode }) {
  const { t: tr } = useI18n();
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && props.onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [props]);
  return (
    <div className="backdrop" onClick={props.onClose}>
      <div
        className="modal panel"
        role="dialog"
        aria-modal="true"
        aria-label={props.title}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <h2>{props.title}</h2>
          <button onClick={props.onClose} aria-label={tr("close")}>
            ×
          </button>
        </div>
        {props.children}
      </div>
    </div>
  );
}

function Briefing({ game, onClose }: { game: Game; onClose: () => void }) {
  const { t: tr } = useI18n();
  const v = game.victim;
  const found = new Date(v.found_time);
  const time = found.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return (
    <Modal title={tr("caseFile")} onClose={onClose}>
      <p>{game.synopsis}</p>
      <h3>{tr("theVictim")}</h3>
      <p>
        <strong>{v.name}</strong>
        {v.age ? `, ${v.age}` : ""}
        {v.occupation ? `, ${v.occupation}` : ""}. {v.description}
      </p>
      <p>
        {tr("foundAt", { place: v.found_at, time })} {v.cause_of_death}.
      </p>
      <h3>{tr("thePlace")}</h3>
      <p>{game.setting}</p>
      <h3>{tr("howToPlay")}</h3>
      <p className="muted">{tr("howToPlayText")}</p>
      <button className="primary" onClick={onClose}>
        {tr("startInvestigating")}
      </button>
    </Modal>
  );
}

function Accuse(props: { game: Game; onClose: () => void; onDone: (game: Game) => void }) {
  const { game, onClose, onDone } = props;
  const { t: tr } = useI18n();
  const [who, setWho] = useState("");
  const [motive, setMotive] = useState("");
  const [method, setMethod] = useState("");
  const [cited, setCited] = useState<string[]>([]);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = () => {
    if (!who) return;
    setSending(true);
    api
      .accuse(game.id, who, motive, method, cited)
      .then(onDone)
      .catch((e: Error) => {
        setError(e.message || tr("serverDown"));
        setSending(false);
      });
  };

  return (
    <Modal title={tr("accuseTitle")} onClose={onClose}>
      <p className="muted">{tr("accuseWarning")}</p>
      <form
        className="accuse"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <label htmlFor="who">{tr("whoIsKiller")}</label>
        <select id="who" value={who} onChange={(e) => setWho(e.target.value)} required>
          <option value="">{tr("choosePerson")}</option>
          {game.people.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>

        <label htmlFor="motive">{tr("why")}</label>
        <textarea id="motive" rows={2} value={motive} onChange={(e) => setMotive(e.target.value)} />

        <label htmlFor="method">{tr("how")}</label>
        <textarea id="method" rows={2} value={method} onChange={(e) => setMethod(e.target.value)} />

        <fieldset>
          <legend>{tr("whichEvidence")}</legend>
          {game.evidence.length === 0 && <p className="muted">{tr("holdNoEvidence")}</p>}
          {game.evidence.map((c) => (
            <label key={c.id} className="check">
              <input
                type="checkbox"
                checked={cited.includes(c.id)}
                onChange={() =>
                  setCited((ids) => (ids.includes(c.id) ? ids.filter((i) => i !== c.id) : [...ids, c.id]))
                }
              />
              {c.name}
            </label>
          ))}
        </fieldset>

        {error && (
          <p className="notice bad" role="alert">
            {error}
          </p>
        )}
        <div className="row end">
          <button type="button" onClick={onClose}>
            {tr("notYet")}
          </button>
          <button className="danger" type="submit" disabled={!who || sending}>
            {sending ? tr("judging") : tr("accuse")}
          </button>
        </div>
      </form>
    </Modal>
  );
}

function Verdict({ result, onLeave }: { result: Result; onLeave: () => void }) {
  const { t: tr, loose } = useI18n();
  const grades = useMemo(
    () => [
      {
        label: tr("gradeKiller"),
        value: loose("grade", result.correct_killer ? "correct" : "wrong"),
        ok: result.correct_killer,
      },
      { label: tr("gradeMotive"), value: loose("grade", result.motive), ok: result.motive === "correct" },
      { label: tr("gradeMethod"), value: loose("grade", result.method), ok: result.method === "correct" },
      {
        label: tr("gradeEvidence"),
        value: tr("nOfM", { n: result.evidence_cited.length, m: result.evidence_required.length }),
        ok: result.evidence_cited.length === result.evidence_required.length,
      },
    ],
    [result, tr, loose],
  );
  const s = result.solution;
  return (
    <div className="verdict">
      <p className="eyebrow">{tr("caseClosed")}</p>
      <h2>{loose("rank", result.rank)}</h2>
      <p className="score">
        {result.points}
        <span> / 100</span>
      </p>
      <p>
        {tr("youAccused")} <strong>{result.accused}</strong>.{" "}
        {result.correct_killer ? tr("youWereRight") : tr("killerWas", { name: s.killer })}
      </p>
      <ul className="grades">
        {grades.map((g) => (
          <li key={g.label} className={g.ok ? "ok" : "off"}>
            <span>{g.label}</span>
            <strong>{g.value}</strong>
          </li>
        ))}
      </ul>

      <h3>{tr("whatHappened")}</h3>
      <p>{s.summary}</p>
      <dl>
        <dt>{tr("motive")}</dt>
        <dd>{s.motive}</dd>
        <dt>{tr("means")}</dt>
        <dd>{s.means}</dd>
        <dt>{tr("opportunity")}</dt>
        <dd>{s.opportunity}</dd>
        <dt>{tr("provingEvidence")}</dt>
        <dd>{result.evidence_required.join(", ")}</dd>
      </dl>
      {result.next_case && <p className="muted">{loose("next", result.next_case)}</p>}
      <button className="primary" onClick={onLeave}>
        {tr("backToCases")}
      </button>
    </div>
  );
}
