import { useEffect, useState } from "react";

interface CaseSummary {
  id: string;
  title: string;
  synopsis: string;
  difficulty: number;
}

export function App() {
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/cases")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.statusText))))
      .then(setCases)
      .catch((e: Error) => setError(e.message));
  }, []);

  return (
    <main style={{ fontFamily: "system-ui, sans-serif", maxWidth: 720, margin: "2rem auto", padding: "0 1rem" }}>
      <h1>DetectivIA</h1>
      {error && <p role="alert">Backend unreachable: {error}</p>}
      {cases.map((c) => (
        <article key={c.id}>
          <h2>{c.title}</h2>
          <p>{c.synopsis}</p>
        </article>
      ))}
    </main>
  );
}
