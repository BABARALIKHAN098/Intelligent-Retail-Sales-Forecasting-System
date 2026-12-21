import { useEffect, useState, type FormEvent } from "react";
import { api } from "./api";

export default function Admin({ refresh }: { refresh: () => Promise<void> }) {
  const [data, D] = useState<any>(),
    [email, S] = useState(""),
    [note, N] = useState(""),
    [review, R] = useState("");
  const user = data?.accounts.find((a: any) => a.email === email);
  async function load() {
    try {
      D(await api("/api/admin"));
    } catch (e: any) {
      N(e.message);
    }
  }
  useEffect(() => {
    void load();
  }, []);
  function action(path: string) {
    return async (e: FormEvent<HTMLFormElement>) => {
      e.preventDefault();
      const form = e.currentTarget;
      const fields = new FormData(form);
      const body: any = Object.fromEntries(fields);
      if (path === "access") {
        body.grants = fields.getAll("grants").map((x) => JSON.parse(String(x)));
        body.disabled = fields.has("disabled");
      }
      if (review !== path) {
        R(path);
        return;
      }
      try {
        await api("/api/admin/" + path, body);
        form.reset();
        S("");
        R("");
        N("Changes saved.");
        await load();
        await refresh();
      } catch (err: any) {
        N(err.message);
      }
    };
  }
  const confirm = (path: string) => (
    <>
      {review === path && (
        <label>
          Confirm your password
          <input
            name="password"
            type="password"
            autoComplete="current-password"
            required
          />
        </label>
      )}
      <button className="primary">
        {review === path ? "Confirm changes" : "Review changes"}
      </button>
    </>
  );
  return (
    <div className="narrow stack">
      <h1>Administration</h1>
      {note && <p role="status">{note}</p>}
      {data && (
        <>
          <section className="panel stack">
            <h2>Workspace access</h2>
            <label>
              Staff account
              <select
                value={email}
                onChange={(e) => {
                  S(e.target.value);
                  R("");
                }}
              >
                <option value="">Invite staff</option>
                {data.accounts.map((a: any) => (
                  <option key={a.id}>{a.email}</option>
                ))}
              </select>
            </label>
            <form className="stack" key={email} onSubmit={action("access")}>
              <label>
                Work email
                <input
                  type="email"
                  defaultValue={email}
                  readOnly={!!email}
                  name="email"
                  required
                />
              </label>
              <label>
                Role
                <select name="role" defaultValue={user?.role}>
                  {["planner", "analyst", "administrator"].map((r) => (
                    <option key={r}>{r}</option>
                  ))}
                </select>
              </label>
              <fieldset>
                <legend>Store and product assignments</legend>
                {data.catalog.map((p: string[]) => (
                  <label key={JSON.stringify(p)} className="check">
                    <input
                      type="checkbox"
                      name="grants"
                      value={JSON.stringify(p)}
                      defaultChecked={user?.grants.some(
                        (g: string[]) =>
                          JSON.stringify(g) === JSON.stringify(p),
                      )}
                    />
                    {p.join(" · ")}
                  </label>
                ))}
              </fieldset>
              {user && (
                <label className="check">
                  <input
                    type="checkbox"
                    name="disabled"
                    defaultChecked={user.disabled}
                  />
                  Suspend account
                </label>
              )}
              {confirm("access")}
            </form>
          </section>
          <form className="panel stack" onSubmit={action("document")}>
            <h2>Publish approved policy</h2>
            <p>
              Effective immediately. New terms and acceptable use versions
              require fresh agreements.
            </p>
            <label>
              Document
              <select name="name">
                {["Terms of Use", "Acceptable Use", "Privacy Notice"].map(
                  (t) => (
                    <option key={t}>{t}</option>
                  ),
                )}
              </select>
            </label>
            <label>
              Version
              <input name="version" required />
            </label>
            <label>
              Change summary
              <input name="summary" required />
            </label>
            <label>
              Approved English text
              <textarea name="body" required />
            </label>
            {confirm("document")}
            <details>
              <summary>Version history</summary>
              {data.documents.map((d: any) => (
                <p key={d.id}>
                  {d.name} · {d.version} · {d.summary}
                </p>
              ))}
            </details>
          </form>
          {data.requests.length > 0 && (
            <form className="panel stack" onSubmit={action("request")}>
              <h2>Privacy requests</h2>
              <label>
                Request
                <select name="id">
                  {data.requests.map((r: any) => (
                    <option key={r.id} value={r.id}>
                      {r.kind} · {r.status} · {r.id} ·{" "}
                      {
                        data.accounts.find((a: any) => a.id === r.subject)
                          ?.email
                      }
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Status
                <select name="status">
                  <option>In review</option>
                  <option>Completed</option>
                  <option>Declined</option>
                </select>
              </label>
              <label>
                Explanation to requester
                <input name="note" required />
              </label>
              {confirm("request")}
            </form>
          )}
          <details className="panel">
            <summary>Recent audit events</summary>
            {data.audit.map((a: any, i: number) => (
              <p key={i}>
                {new Date(a.at * 1000).toISOString()} · {a.subject} · {a.action}{" "}
                · {a.target}
              </p>
            ))}
          </details>
        </>
      )}
    </div>
  );
}
