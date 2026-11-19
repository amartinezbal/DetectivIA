// The words of the page, in English and Spanish. The case itself (names, what people say)
// comes from the server in the language the case was written in.

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

export type Lang = "en" | "es";

export const LANGUAGES: { code: Lang; name: string }[] = [
  { code: "en", name: "English" },
  { code: "es", name: "Español" },
];

const en = {
  tagline: "A murder. A house full of people. One of them did it.",
  language: "Language",
  loading: "Opening your case…",

  // menu
  newCase: "Write a new case",
  newCaseHelp:
    "A new mystery is written for you, at the difficulty your past games suggest. It takes about four minutes.",
  newCaseLanguage: "It will be written in English. Change the language at the top to get it in Spanish.",
  themeLabel: "Where should it happen? (optional)",
  themePlaceholder: "a 1950s ocean liner, a mountain hotel in winter…",
  writeIt: "Write it",
  soFar: "{time} so far",
  attempt: " · attempt {n} of {total}",
  slowWhileWriting: "Characters answer slowly while a case is being written.",
  ready: "is ready.",
  playIt: "Play it",
  couldNotWrite: "The case could not be written.",
  cases: "Cases",
  lookingForCases: "Looking for cases…",
  noCases: "No cases yet. Write the first one above.",
  suspects: "{n} suspects",
  people: "{n} people",
  generated: "generated",
  handWritten: "written by hand",
  played: "played",
  play: "Play",
  playAgain: "Play again",
  opening: "Opening…",
  otherLanguage: "This case is in {language}: its people speak {language}.",
  stage_starting: "Getting ready",
  stage_premise: "Inventing the setting and the victim",
  stage_cast: "Inventing the people",
  stage_truth: "Deciding what really happened",
  stage_timeline: "Writing the evening, hour by hour",
  stage_clues: "Planting the evidence",
  stage_knowledge: "Writing what everyone knows",
  stage_review: "Checking the case for mistakes",
  stage_repair: "Rewriting a mistake",

  // game
  caseFile: "Case file",
  accuse: "Accuse",
  leave: "Leave",
  backToCases: "Back to cases",
  tabPeople: "People & places",
  tabTalk: "Conversation",
  tabEvidence: "Evidence ({n})",
  peopleTitle: "People",
  placesTitle: "Places",
  evidenceTitle: "Evidence",
  search: "Search",
  searchAgain: "Search again",
  newLead: "new lead",
  silent: "silent",
  found: "In the {place} you find: {names}.",
  foundNothing: "You search the {place} and find nothing new.",
  newEvidence: "New evidence: {names}.",
  newLeadNotice: "New lead: the {places} is worth searching.",
  somethingWrong: "Something went wrong.",
  whoToTalkTo: "Who do you want to talk to?",
  whoToTalkToHelp:
    "Choose someone from the list, or search a place for evidence first. How you speak to people matters: kindness, pressure and evidence each work on different people.",
  trust: "Trust",
  fear: "Fear",
  suspicion: "Suspicion",
  outOf100: "{label}: {n} of 100",
  notSpokenYet: "You haven't spoken to {name} yet.",
  shown: "Shown: {names}",
  isThinking: "{name} is thinking…",
  makesNoSense: "Makes no sense?",
  markedWrong: "Marked as wrong",
  flagTitle: "Mark this reply as making no sense",
  unflagTitle: "Remove the mark",
  flagPrompt: "What was wrong with this reply? (optional)",
  showing: "Showing:",
  sayPlaceholder: "Say something to {name}…",
  say: "Say",
  explainThis: "Explain this.",
  composerHint: 'Enter to speak. To show evidence, press "Show" on it in the evidence list.',
  noEvidence: "Nothing yet. Search the places, and listen to what people tell you.",
  foundIn: "Found in the {place}",
  toldBy: "Told by {name}",
  show: "Show",
  willBeShown: "Will be shown ×",
  close: "Close",

  // briefing
  theVictim: "The victim",
  foundAt: "Found in the {place} at {time}.",
  thePlace: "The place",
  howToPlay: "How to play",
  howToPlayText:
    "Search the places for evidence. Talk to the people: some will lie, and some will only speak once they trust you, fear you, or see the right piece of evidence. Some things are out of sight until someone tells you where to look. When you know who did it, why and how, press Accuse. That ends the case.",
  startInvestigating: "Start investigating",

  // accusation
  accuseTitle: "Make your accusation",
  accuseWarning: "This closes the case. You will not be able to ask anything else.",
  whoIsKiller: "Who is the killer?",
  choosePerson: "Choose a person…",
  why: "Why did they do it?",
  how: "How did they do it?",
  whichEvidence: "Which evidence proves it?",
  holdNoEvidence: "You hold no evidence.",
  notYet: "Not yet",
  judging: "Judging…",

  // verdict
  caseClosed: "Case closed",
  youAccused: "You accused",
  youWereRight: "You were right.",
  killerWas: "The killer was {name}.",
  gradeKiller: "Killer",
  gradeMotive: "Motive",
  gradeMethod: "Method",
  gradeEvidence: "Key evidence",
  nOfM: "{n} of {m}",
  grade_correct: "correct",
  grade_partial: "partly right",
  grade_wrong: "wrong",
  whatHappened: "What really happened",
  motive: "Motive",
  means: "Means",
  opportunity: "Opportunity",
  provingEvidence: "Evidence that proves it",
  next_harder: "The next generated case will be harder.",
  next_easier: "The next generated case will be a little easier.",
  "rank_Master detective": "Master detective",
  rank_Inspector: "Inspector",
  rank_Constable: "Constable",
  "rank_Case failed": "Case failed",

  // moods
  mood_neutral: "neutral",
  mood_calm: "calm",
  mood_nervous: "nervous",
  mood_defensive: "defensive",
  mood_angry: "angry",
  mood_afraid: "afraid",
  mood_sad: "sad",
  mood_relieved: "relieved",
  mood_smug: "smug",

  serverDown: "The game server is not answering. Is it running?",
  pausedTitle: "The game is paused",
  pausedBody:
    "The free credits that keep the detectives' server running are used up for now. Please come back later.",
  pausedRetry: "Try again",
  pausedChecking: "Checking…",

  // ways to open a conversation; said in the language of the case
  startersTitle: "Not sure how to begin? Try one of these:",
  starter_alibi: "Where were you when {victim} died?",
  starter_relation: "How did you know {victim}?",
  starter_noticed: "Did you notice anything unusual that day?",
  starter_suspect: "Who do you think could have wanted {victim} dead?",
  starter_kind: "This must be hard for you. Take your time and tell me what happened.",
};

type Key = keyof typeof en;

const es: Record<Key, string> = {
  tagline: "Un asesinato. Una casa llena de gente. Uno de ellos lo hizo.",
  language: "Idioma",
  loading: "Abriendo tu caso…",

  newCase: "Escribir un caso nuevo",
  newCaseHelp:
    "Se escribe un misterio nuevo para ti, con la dificultad que sugieren tus partidas anteriores. Tarda unos cuatro minutos.",
  newCaseLanguage: "Se escribirá en español. Cambia el idioma arriba para tenerlo en inglés.",
  themeLabel: "¿Dónde quieres que ocurra? (opcional)",
  themePlaceholder: "un transatlántico de los años 50, un hotel de montaña en invierno…",
  writeIt: "Escribirlo",
  soFar: "{time} hasta ahora",
  attempt: " · intento {n} de {total}",
  slowWhileWriting: "Los personajes responden despacio mientras se escribe un caso.",
  ready: "está listo.",
  playIt: "Jugarlo",
  couldNotWrite: "No se pudo escribir el caso.",
  cases: "Casos",
  lookingForCases: "Buscando casos…",
  noCases: "Aún no hay casos. Escribe el primero arriba.",
  suspects: "{n} sospechosos",
  people: "{n} personas",
  generated: "generado",
  handWritten: "escrito a mano",
  played: "jugado",
  play: "Jugar",
  playAgain: "Jugar otra vez",
  opening: "Abriendo…",
  otherLanguage: "Este caso está en {language}: sus personajes hablan {language}.",
  stage_starting: "Preparando",
  stage_premise: "Inventando el lugar y la víctima",
  stage_cast: "Inventando a las personas",
  stage_truth: "Decidiendo lo que ocurrió de verdad",
  stage_timeline: "Escribiendo la noche, hora a hora",
  stage_clues: "Colocando las pruebas",
  stage_knowledge: "Escribiendo lo que sabe cada persona",
  stage_review: "Revisando el caso en busca de errores",
  stage_repair: "Reescribiendo un error",

  caseFile: "Expediente",
  accuse: "Acusar",
  leave: "Salir",
  backToCases: "Volver a los casos",
  tabPeople: "Personas y lugares",
  tabTalk: "Conversación",
  tabEvidence: "Pruebas ({n})",
  peopleTitle: "Personas",
  placesTitle: "Lugares",
  evidenceTitle: "Pruebas",
  search: "Registrar",
  searchAgain: "Registrar otra vez",
  newLead: "nueva pista",
  silent: "en silencio",
  found: "Registras: {place}. Encuentras: {names}.",
  foundNothing: "Registras: {place}. No encuentras nada nuevo.",
  newEvidence: "Nueva prueba: {names}.",
  newLeadNotice: "Nueva pista: merece la pena registrar: {places}.",
  somethingWrong: "Algo ha fallado.",
  whoToTalkTo: "¿Con quién quieres hablar?",
  whoToTalkToHelp:
    "Elige a alguien de la lista, o registra antes un lugar en busca de pruebas. Importa cómo hablas a la gente: la amabilidad, la presión y las pruebas funcionan con personas distintas.",
  trust: "Confianza",
  fear: "Miedo",
  suspicion: "Recelo",
  outOf100: "{label}: {n} de 100",
  notSpokenYet: "Aún no has hablado con {name}.",
  shown: "Mostrado: {names}",
  isThinking: "{name} está pensando…",
  makesNoSense: "¿No tiene sentido?",
  markedWrong: "Marcada como errónea",
  flagTitle: "Marcar esta respuesta como sin sentido",
  unflagTitle: "Quitar la marca",
  flagPrompt: "¿Qué estaba mal en esta respuesta? (opcional)",
  showing: "Vas a mostrar:",
  sayPlaceholder: "Dile algo a {name}…",
  say: "Decir",
  explainThis: "Explique esto.",
  composerHint: "Intro para hablar. Para mostrar una prueba, pulsa «Mostrar» en la lista de pruebas.",
  noEvidence: "Nada todavía. Registra los lugares y escucha lo que te cuenta la gente.",
  foundIn: "Encontrado en: {place}",
  toldBy: "Contado por {name}",
  show: "Mostrar",
  willBeShown: "Se mostrará ×",
  close: "Cerrar",

  theVictim: "La víctima",
  foundAt: "Hallada en: {place}, a las {time}.",
  thePlace: "El lugar",
  howToPlay: "Cómo se juega",
  howToPlayText:
    "Registra los lugares en busca de pruebas. Habla con la gente: algunos mentirán, y otros solo hablarán cuando confíen en ti, te teman o vean la prueba adecuada. Algunas cosas no están a la vista hasta que alguien te dice dónde mirar. Cuando sepas quién lo hizo, por qué y cómo, pulsa Acusar. Eso cierra el caso.",
  startInvestigating: "Empezar a investigar",

  accuseTitle: "Haz tu acusación",
  accuseWarning: "Esto cierra el caso. No podrás preguntar nada más.",
  whoIsKiller: "¿Quién es el asesino?",
  choosePerson: "Elige a una persona…",
  why: "¿Por qué lo hizo?",
  how: "¿Cómo lo hizo?",
  whichEvidence: "¿Qué pruebas lo demuestran?",
  holdNoEvidence: "No tienes ninguna prueba.",
  notYet: "Todavía no",
  judging: "Juzgando…",

  caseClosed: "Caso cerrado",
  youAccused: "Has acusado a",
  youWereRight: "Tenías razón.",
  killerWas: "El asesino era {name}.",
  gradeKiller: "Asesino",
  gradeMotive: "Móvil",
  gradeMethod: "Método",
  gradeEvidence: "Pruebas clave",
  nOfM: "{n} de {m}",
  grade_correct: "correcto",
  grade_partial: "en parte",
  grade_wrong: "incorrecto",
  whatHappened: "Lo que ocurrió de verdad",
  motive: "Móvil",
  means: "Medio",
  opportunity: "Oportunidad",
  provingEvidence: "Pruebas que lo demuestran",
  next_harder: "El próximo caso generado será más difícil.",
  next_easier: "El próximo caso generado será algo más fácil.",
  "rank_Master detective": "Detective magistral",
  rank_Inspector: "Inspector",
  rank_Constable: "Agente",
  "rank_Case failed": "Caso fallido",

  mood_neutral: "neutral",
  mood_calm: "en calma",
  mood_nervous: "nervioso",
  mood_defensive: "a la defensiva",
  mood_angry: "enfadado",
  mood_afraid: "asustado",
  mood_sad: "triste",
  mood_relieved: "aliviado",
  mood_smug: "satisfecho",

  serverDown: "El servidor del juego no responde. ¿Está en marcha?",
  pausedTitle: "El juego está en pausa",
  pausedBody:
    "Se han agotado por ahora los créditos gratuitos que mantienen el servidor en marcha. Vuelve a intentarlo más tarde.",
  pausedRetry: "Reintentar",
  pausedChecking: "Comprobando…",

  startersTitle: "¿No sabes cómo empezar? Prueba con una de estas:",
  starter_alibi: "¿Dónde estaba usted cuando murió {victim}?",
  starter_relation: "¿De qué conocía a {victim}?",
  starter_noticed: "¿Notó algo fuera de lo normal ese día?",
  starter_suspect: "¿Quién cree que podía querer ver muerto a {victim}?",
  starter_kind: "Esto debe de ser duro para usted. Tómese su tiempo y cuénteme qué pasó.",
};

const WORDS: Record<Lang, Record<Key, string>> = { en, es };

export type Translate = (key: Key, values?: Record<string, string | number>) => string;

/** A word that may not be in the list (a mood or a rank the server adds later): the
 *  translation if there is one, the word itself otherwise. */
export type Loose = (prefix: "mood" | "rank" | "grade" | "next", word: string) => string;

interface I18n {
  lang: Lang;
  setLang: (lang: Lang) => void;
  t: Translate;
  loose: Loose;
}

const STORED = "detectivia.lang";

function initial(): Lang {
  try {
    const saved = localStorage.getItem(STORED);
    if (saved === "en" || saved === "es") return saved;
  } catch {
    // no storage: fall through to the browser's language
  }
  return navigator.language.toLowerCase().startsWith("es") ? "es" : "en";
}

const Context = createContext<I18n | null>(null);

export function I18nProvider({ children }: { children: React.ReactNode }) {
  const [lang, setLangState] = useState<Lang>(initial);

  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
    try {
      localStorage.setItem(STORED, next);
    } catch {
      // the choice just won't be remembered
    }
  }, []);

  const value = useMemo<I18n>(() => {
    const words = WORDS[lang];
    const t: Translate = (key, values) =>
      words[key].replace(/\{(\w+)\}/g, (_, name: string) => String(values?.[name] ?? ""));
    const loose: Loose = (prefix, word) =>
      (words as Record<string, string>)[`${prefix}_${word}`] ?? word;
    return { lang, setLang, t, loose };
  }, [lang, setLang]);

  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export function useI18n(): I18n {
  const value = useContext(Context);
  if (!value) throw new Error("useI18n needs an I18nProvider above it");
  return value;
}

const STARTERS = ["kind", "relation", "alibi", "noticed", "suspect"] as const;

/** Lines to open a conversation with, in the language of the case (which is the one its
 *  people speak), whatever the language of the page. */
export function starters(caseLanguage: string, victim: string): string[] {
  const words = WORDS[caseLanguage === "es" ? "es" : "en"];
  return STARTERS.map((k) => words[`starter_${k}`].replace("{victim}", victim));
}

export function languageName(code: string, lang: Lang): string {
  const names: Record<string, Record<Lang, string>> = {
    en: { en: "English", es: "inglés" },
    es: { en: "Spanish", es: "español" },
  };
  return names[code]?.[lang] ?? code;
}

export function LanguagePicker() {
  const { lang, setLang, t } = useI18n();
  return (
    <div className="lang" role="group" aria-label={t("language")}>
      {LANGUAGES.map((l) => (
        <button
          key={l.code}
          className={l.code === lang ? "on" : ""}
          aria-pressed={l.code === lang}
          onClick={() => setLang(l.code)}
        >
          {l.name}
        </button>
      ))}
    </div>
  );
}
