// The shapes the backend sends (backend/src/detectivia_backend/views.py) and the calls.

export interface CaseCard {
  id: string;
  title: string;
  synopsis: string;
  place: string;
  era: string;
  suspects: number;
  people: number;
  language: string;
  origin: "generated" | "written by hand";
  played: boolean;
  created_at: string;
}

export interface Clue {
  id: string;
  name: string;
  description: string;
  kind: string;
  found_in: string | null;
  told_by: string | null;
}

export interface Turn {
  index: number;
  player: string;
  presented: string[];
  reply: string;
  emotion: string;
  new_clues: string[];
  new_leads?: string[]; // absent from a server started before leads existed
  flagged: boolean;
}

export interface Person {
  id: string;
  name: string;
  age: number | null;
  occupation: string | null;
  role: string;
  relationship: string;
  description: string;
  emotion: string;
  trust: number;
  fear: number;
  suspicion: number;
  silent: boolean;
  turns: Turn[];
}

export interface Place {
  id: string;
  name: string;
  searched: boolean;
  lead: boolean;
}

export interface Victim {
  name: string;
  age: number | null;
  occupation: string | null;
  description: string;
  cause_of_death: string;
  found_at: string;
  found_time: string;
}

export interface Result {
  points: number;
  rank: string;
  correct_killer: boolean;
  accused: string;
  motive: string;
  method: string;
  evidence_cited: string[];
  evidence_required: string[];
  solution: {
    killer_id: string;
    killer: string;
    motive: string;
    means: string;
    opportunity: string;
    summary: string;
  };
  next_case: "harder" | "easier" | null;
}

export interface Game {
  id: string;
  case_id: string;
  title: string;
  language: string;
  synopsis: string;
  place: string;
  era: string;
  setting: string;
  victim: Victim;
  people: Person[];
  places: Place[];
  evidence: Clue[];
  result: Result | null;
}

export interface Generation {
  state: "running" | "done" | "failed";
  stage: string;
  attempt: number;
  attempts: number;
  seconds: number;
  language: string;
  case_id: string | null;
  title: string | null;
  message: string | null;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "");
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const data = await response.json();
      if (typeof data.detail === "string") detail = data.detail;
    } catch {
      // not JSON: keep the status text
    }
    if (response.status >= 500 && response.status !== 503 && !detail) {
      detail = "The game server failed.";
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export const api = {
  cases: () => call<CaseCard[]>("/cases"),
  generation: () => call<Generation | null>("/generation"),
  generate: (theme: string, language: string) =>
    call<Generation>("/generation", { theme: theme.trim() || null, language }),
  start: (caseId: string) => call<Game>("/games", { case_id: caseId }),
  game: (id: string) => call<Game>(`/games/${id}`),
  search: (id: string, place: string) =>
    call<{ found: Clue[]; game: Game }>(`/games/${id}/search`, { place }),
  talk: (id: string, person: string, text: string, show: string[]) =>
    call<Game>(`/games/${id}/talk`, { person, text, show }),
  accuse: (id: string, person: string, motive: string, method: string, evidence: string[]) =>
    call<Game>(`/games/${id}/accuse`, { person, motive, method, evidence }),
  flag: (id: string, person: string, turn: number, note: string) =>
    call<Game>(`/games/${id}/flag`, { person, turn, note }),
};
