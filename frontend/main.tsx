import { useEffect, useRef, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowRight,
  ArrowLeft,
  Eye,
  EyeOff,
  LogOut,
  ChartSpline,
  SlidersHorizontal,
  ShieldCheck,
  Users,
  ChartColumn,
  Menu,
  X,
  Building2,
  KeyRound,
  ChevronDown,
} from "lucide-react";
import "@fontsource-variable/inter/index.css";
import "./style.css";
import { Forecast, Advanced } from "./Forecast";
import { api } from "./api";
import Admin from "./Admin";

const brand = (
  <div className="brand">
    <svg viewBox="0 0 32 32" aria-hidden="true">
      <path
        fill="currentColor"
        d="M2 14l7-4v18H2zm10-6 7-4v24h-7zm10 10 7-4v14h-7z"
      />
    </svg>
    RetailIQ
  </div>
);
const reset = location.hash.startsWith("#reset=") ? location.hash.slice(7) : "";
if (reset) history.replaceState(null, "", "/");
const timestamp = (n: number) => new Date(n * 1000).toLocaleString("en-US");
const channel = new BroadcastChannel("retail-session");
const nav = [
  ["Forecasts", ChartSpline],
  ["Performance", ChartColumn],
  ["Advanced", SlidersHorizontal],
  ["Account and privacy", ShieldCheck],
  ["Administration", Users],
] as const;

function App() {
  const [account, Q] = useState(false);
  const [m, M] = useState<any>(),
    [info, P] = useState<any>({ documents: [] }),
    [page, G] = useState("Forecasts"),
    [dialog, H] = useState(""),
    [error, E] = useState(""),
    [message, N] = useState(""),
    [mode, U] = useState(reset ? "reset" : "login"),
    [visible, V] = useState(false),
    [busy, B] = useState(false),
    [drawer, L] = useState(false),
    [remaining, R] = useState(1800),
    [allow, A] = useState(false),
    [accepted, C] = useState<string[]>([]);
  const modal = useRef<HTMLDialogElement>(null),
    menu = useRef<HTMLButtonElement>(null),
    epoch = useRef(0);
  const versions = info.documents.map((d: any) => d.id);
  const receipt = (id: string) =>
    m?.history?.some((e: any) => e.target === id && e.action === "agreement");
  const saved =
    m?.history?.find((e: any) => e.target === "Usage analytics")?.action ===
    "allowed";
  const doc = info.documents.find((d: any) => d.name === dialog);
  const review = m?.stage === "review" && page !== "Account and privacy";
  const challenge = m?.stage === "challenge";
  const go = (p: string) => {
    G(p);
    L(false);
    Q(false);
    E("");
    N("");
    window.scrollTo(0, 0);
    requestAnimationFrame(() => {
      const heading = document.querySelector<HTMLElement>("main h1");
      if (heading) {
        heading.tabIndex = -1;
        heading.focus();
      }
    });
  };
  async function refresh() {
    const id = ++epoch.current;
    try {
      const [i, u] = await Promise.all([
        api("/api/documents"),
        api("/api/me").catch((e) => {
          if (e.status !== 401) throw e;
          return null;
        }),
      ]);
      if (id !== epoch.current) return;
      P(i);
      M(u);
      R(u?.expires - Date.now() / 1000);
      A(
        u?.history?.find((e: any) => e.target === "Usage analytics")?.action ===
          "allowed",
      );
      if (u?.stage === "review" && i.documents.length === 3)
        await api("/api/policies", {
          action: "present",
          versions: i.documents.map((d: any) => d.id),
        });
    } catch (e: any) {
      if (id === epoch.current) {
        M(null);
        E(e.message);
      }
    }
  }
  function clear() {
    epoch.current++;
    M(undefined);
    C([]);
    V(false);
    H("");
    go("Forecasts");
  }
  useEffect(() => {
    const check = () => {
      clear();
      void refresh();
    };
    channel.onmessage = check;
    window.addEventListener("recheck", check);
    window.addEventListener("pagehide", () => {
      document.body.style.visibility = "hidden";
    });
    window.addEventListener("pageshow", (e) => {
      if (e.persisted) location.reload();
    });
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") check();
    });
    check();
  }, []);
  useEffect(() => {
    if (dialog) modal.current?.showModal();
    else modal.current?.close();
  }, [dialog]);
  useEffect(() => {
    if (!m?.expires) return;
    const check = setInterval(() => {
      api("/api/me")
        .then((v) => {
          if (v.session !== m.session || v.stage !== m.stage) {
            clear();
            void refresh();
          }
        })
        .catch(() => {
          clear();
          void refresh();
        });
    }, 30000);
    const timer = setInterval(() => {
      const n = m.expires - Date.now() / 1000;
      R(n);
      if (n <= 0) {
        clear();
        void refresh();
      }
    }, 1000);
    return () => {
      clearInterval(timer);
      clearInterval(check);
    };
  }, [m]);
  async function run(fn: () => Promise<void>) {
    B(true);
    E("");
    N("");
    try {
      await fn();
    } catch (e: any) {
      E(e.message);
      if (e.status === 409) await refresh();
    } finally {
      B(false);
    }
  }
  function logout(decline = false) {
    clear();
    void run(async () => {
      try {
        await api(
          decline ? "/api/policies" : "/api/logout",
          decline ? { action: "decline", versions } : {},
        );
      } finally {
        M(null);
        channel.postMessage("logout");
      }
    });
  }
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget,
      data = Object.fromEntries(new FormData(form));
    void run(async () => {
      const v = await api("/api/" + (challenge ? "verify" : mode), {
        ...data,
        ...(mode === "reset" ? { token: reset } : {}),
      });
      form.reset();
      V(false);
      U("login");
      if (mode === "recover") {
        N(v.message);
        return;
      }
      if (mode === "reset") N("Password saved. Sign in to continue.");
      await refresh();
      channel.postMessage("session");
    });
  }
  const feedback = (
    <>
      {error && <div role="alert">{error}</div>}
      {message && <p role="status">{message}</p>}
    </>
  );
  const links = (
    <footer>
      {[
        "Terms of Use",
        "Privacy Notice",
        "Acceptable Use",
        "Cookie settings",
        "Accessibility",
        "Support",
      ].map((t) => (
        <button key={t} onClick={() => H(t)}>
          {t}
        </button>
      ))}
    </footer>
  );
  const prefs = info.analytics ? (
    <div className="stack">
      <label className="check">
        <input
          type="checkbox"
          checked={allow}
          onChange={(e) => A(e.target.checked)}
        />
        Usage analytics
      </label>
      <div className="row">
        <button onClick={() => A(false)}>Reject optional</button>
        <button onClick={() => A(true)}>Allow optional</button>
      </div>
      <small>{allow === saved ? "Saved" : "Unsaved"}</small>
    </div>
  ) : (
    <p>No optional tracking is enabled.</p>
  );
  const save = () =>
    run(async () => {
      await api("/api/policies", { action: "preferences", allow, versions });
      await refresh();
      channel.postMessage("preferences");
      N("Preferences saved.");
    });
  const pop = (
    <dialog ref={modal} onCancel={() => H("")} aria-label={dialog}>
      <div className="between">
        <h2>{dialog}</h2>
        <button aria-label="Close" onClick={() => H("")}>
          <X />
        </button>
      </div>
      {doc ? (
        <>
          <small>
            English · {doc.version} ·{" "}
            {doc.effective ? timestamp(doc.effective) : "Local preview"}
          </small>
          <p>{doc.summary}</p>
          <p className="whitespace-pre-wrap">{doc.body}</p>
        </>
      ) : dialog === "Cookie settings" ? (
        <>
          <p>
            RetailIQ uses an essential session cookie for sign-in and security.
            It lasts five minutes during verification and 30 minutes after
            sign-in.
          </p>
          {m?.history ? (
            <>
              {prefs}
              {info.analytics && (
                <button onClick={save}>Save preferences</button>
              )}
            </>
          ) : (
            <p>Optional collection is off on this device.</p>
          )}
        </>
      ) : (
        <p>
          {dialog === "Accessibility"
            ? "Use the keyboard to navigate controls and the table to read each forecast value. For assistance, contact "
            : dialog === "Support"
              ? "For access or account recovery, contact "
              : "Document unavailable. Contact "}
          {info.support || "your administrator"}.
        </p>
      )}
    </dialog>
  );

  if (m === undefined) return <main role="status">Opening RetailIQ…</main>;
  if (!m || challenge)
    return (
      <div className="entry">
        <aside className="art">
          {brand}
          <div className="intro">
            <div className="eyebrow">Demand planning</div>
            <h1>
              Daily demand,
              <br />
              in context.
            </h1>
            <p>
              Review forecasts for your stores and explore the evidence behind
              each estimate.
            </p>
          </div>
          <svg
            viewBox="0 0 760 480"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            {Array.from({ length: 32 }, (_, i) => (
              <path
                key={i}
                d={`M-20 ${250 + i * 6} C140 ${260 - i * 4} 190 ${50 + i * 13} 350 ${160 + i * 6} S570 ${300 - i * 9} 790 ${12 + i * 12}`}
                stroke={i % 6 ? "#72d8c8" : "#c2fff5"}
                strokeWidth={i % 6 ? 1 : 1.5}
                fill="none"
                opacity={0.25 + i * 0.013}
              />
            ))}
          </svg>
        </aside>
        <div className="signin">
          <div>
            {brand}
            <form className="stack" onSubmit={submit}>
              <div>
                <h1>
                  {challenge
                    ? "Verify your identity"
                    : mode === "recover"
                      ? "Recover access"
                      : mode === "reset"
                        ? "Set a password"
                        : "Sign in to RetailIQ"}
                </h1>
                <p>
                  {challenge
                    ? "Enter the six-digit code from your authenticator."
                    : mode === "recover"
                      ? "Enter your work email to request a reset link."
                      : mode === "reset"
                        ? "Use at least 12 characters."
                        : "Use your work account to continue."}
                </p>
              </div>
              {challenge ? (
                <>
                  {m.key && (
                    <p>
                      Set up your authenticator with this key{" "}
                      <code>{m.key}</code>
                    </p>
                  )}
                  <label>
                    Verification code
                    <input
                      required
                      autoComplete="one-time-code"
                      inputMode="numeric"
                      pattern="[0-9]{6}"
                      name="code"
                    />
                  </label>
                </>
              ) : (
                <>
                  {mode !== "reset" && (
                    <label>
                      Work email
                      <input
                        name="email"
                        type="email"
                        placeholder="you@company.com"
                        required
                        autoComplete="username"
                      />
                    </label>
                  )}
                  {mode !== "recover" && (
                    <div>
                      <div className="between">
                        <label htmlFor="password">Password</label>
                        {mode === "login" && (
                          <button
                            className="link"
                            type="button"
                            onClick={() => {
                              U("recover");
                              E("");
                              V(false);
                            }}
                          >
                            Forgot password?
                          </button>
                        )}
                      </div>
                      <div className="password">
                        <input
                          name="password"
                          id="password"
                          required
                          minLength={mode === "reset" ? 12 : 1}
                          type={visible ? "text" : "password"}
                          autoComplete={
                            mode === "reset"
                              ? "new-password"
                              : "current-password"
                          }
                        />
                        <button
                          type="button"
                          aria-label={
                            visible ? "Hide password" : "Show password"
                          }
                          onClick={() => V(!visible)}
                        >
                          {visible ? <EyeOff /> : <Eye />}
                        </button>
                      </div>
                    </div>
                  )}
                </>
              )}
              {feedback}
              <button className="primary" disabled={busy}>
                {challenge
                  ? "Verify"
                  : mode === "recover"
                    ? "Send recovery link"
                    : mode === "reset"
                      ? "Save password"
                      : "Sign in"}
                <ArrowRight />
              </button>
              {challenge || mode !== "login" ? (
                <button
                  type="button"
                  onClick={() => {
                    if (challenge) logout();
                    U("login");
                    E("");
                  }}
                >
                  <ArrowLeft />
                  {challenge ? "Cancel" : "Back to sign in"}
                </button>
              ) : (
                <div className="access">
                  Need access?{" "}
                  <button
                    type="button"
                    className="link"
                    onClick={() => H("Support")}
                  >
                    Contact your administrator
                  </button>
                </div>
              )}
            </form>
          </div>
          {links}
        </div>
        {pop}
      </div>
    );

  const options = nav.filter(([n]) =>
    m.stage === "review"
      ? n === "Account and privacy"
      : n === "Advanced"
        ? m.role === "analyst"
        : n === "Administration"
          ? m.role === "administrator"
          : true,
  );
  return (
    <div
      className="shell"
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          Q(false);
          if (drawer) {
            L(false);
            menu.current?.focus();
          }
        }
      }}
    >
      <aside className={"rail " + (drawer ? "open" : "")}>
        {brand}
        <nav aria-label="Workspace">
          {m.stage === "review" && (
            <button onClick={() => go("Forecasts")}>Policy review</button>
          )}
          {options.map(([n, Icon]) => (
            <button
              key={n}
              aria-current={page === n ? "page" : undefined}
              onClick={() => go(n)}
            >
              <Icon />
              {n}
            </button>
          ))}
        </nav>
        <button onClick={() => logout()}>
          <LogOut />
          Sign out
        </button>
      </aside>
      <div className="workspace">
        <header>
          <button
            className="menu"
            ref={menu}
            aria-expanded={drawer}
            onClick={() => {
              L(!drawer);
              if (!drawer)
                requestAnimationFrame(() =>
                  document
                    .querySelector<HTMLButtonElement>(".rail nav button")
                    ?.focus(),
                );
            }}
          >
            {drawer ? <X /> : <Menu />} Menu
          </button>
          <span>
            <Building2 />
            {info.workspace}
          </span>
          <div className="account">
            <button aria-expanded={account} onClick={() => Q(!account)}>
              <i aria-hidden="true">{m.email[0].toUpperCase()}</i>Account{" "}
              <ChevronDown />
            </button>
            {account && (
              <div className="panel stack">
                <small>{m.email}</small>
                <button onClick={() => go("Account and privacy")}>
                  Account and privacy
                </button>
                <button onClick={() => logout()}>Sign out</button>
              </div>
            )}
          </div>
        </header>
        <main>
          {remaining < 120 && (
            <div role="alert">
              Session ends in {Math.ceil(remaining)} seconds.{" "}
              <button
                onClick={() =>
                  run(async () => {
                    await api("/api/extend", {});
                    await refresh();
                  })
                }
              >
                Extend session
              </button>
            </div>
          )}
          {feedback}
          {review ? (
            <div className="narrow stack">
              <h1>Review your workspace policies</h1>
              <section className="panel stack">
                {info.documents.length !== 3 && (
                  <div role="alert">
                    Required documents are unavailable. Contact {info.support}.{" "}
                    <button onClick={() => run(refresh)}>Retry</button>
                  </div>
                )}
                <h2>Required agreements</h2>
                <p>Your workspace requires these agreements for access.</p>
                {info.documents
                  .filter(
                    (d: any) => d.name !== "Privacy Notice" && !receipt(d.id),
                  )
                  .map((d: any) => (
                    <div key={d.id}>
                      <label className="check">
                        <input
                          type="checkbox"
                          checked={accepted.includes(d.id)}
                          onChange={(e) =>
                            C(
                              e.target.checked
                                ? [...accepted, d.id]
                                : accepted.filter((x) => x !== d.id),
                            )
                          }
                        />
                        I agree to the {d.name}
                        {d.name === "Acceptable Use" ? " Policy" : ""}
                      </label>
                      <button className="link" onClick={() => H(d.name)}>
                        Read {d.name} · {d.version} ·{" "}
                        {d.effective ? timestamp(d.effective) : "Local preview"}
                      </button>
                    </div>
                  ))}
                <h2>How we use your information</h2>
                <p>
                  {
                    info.documents.find((d: any) => d.name === "Privacy Notice")
                      ?.summary
                  }
                </p>
                <button className="link" onClick={() => H("Privacy Notice")}>
                  Read Privacy Notice
                </button>
                <h2>Optional choices</h2>
                {prefs}
                <button className="link" onClick={() => H("Cookie settings")}>
                  Manage choices
                </button>
                <button
                  className="primary"
                  disabled={busy}
                  onClick={() =>
                    run(async () => {
                      await api("/api/policies", {
                        action: "agree",
                        accepted,
                        versions,
                        allow,
                      });
                      await refresh();
                      channel.postMessage("review");
                    })
                  }
                >
                  Save and continue
                </button>
                <button onClick={() => logout(true)}>
                  Decline and sign out
                </button>
              </section>
            </div>
          ) : page === "Account and privacy" ? (
            <div className="stack narrow">
              <h1>Account and privacy</h1>
              <section className="panel stack">
                <h2>{m.email}</h2>
                <p>
                  {m.role} · {m.sessions.length} active sessions
                </p>
                {m.sessions.map((s: any) => (
                  <small key={s.id}>
                    {s.id === m.session ? "This session" : "Other session"} ·
                    expires {timestamp(s.expires)}
                  </small>
                ))}
                <button
                  onClick={() =>
                    run(async () => {
                      await api("/api/revoke", {});
                      await refresh();
                    })
                  }
                >
                  <KeyRound />
                  End other sessions
                </button>
                <button onClick={() => logout()}>Sign out</button>
              </section>
              <section className="panel stack">
                <h2>Optional data use</h2>
                {prefs}
                {info.analytics && (
                  <button onClick={save}>Save preferences</button>
                )}
                <details>
                  <summary>View decision history</summary>
                  {m.history.map((e: any, i: number) => {
                    const d = m.versions.find((v: any) => v.id === e.target);
                    return (
                      <p key={i}>
                        {timestamp(e.at)} ·{" "}
                        {d ? d.name + " " + d.version : e.target} · {e.action}
                      </p>
                    );
                  })}
                </details>
              </section>
              <form
                className="panel stack"
                onSubmit={(e) => {
                  e.preventDefault();
                  const kind = new FormData(e.currentTarget).get("kind");
                  run(async () => {
                    const v = await api("/api/requests", { kind });
                    await refresh();
                    N("Submitted · " + v.reference);
                  });
                }}
              >
                <h2>Your information</h2>
                <label>
                  Request type
                  <select name="kind">
                    {[
                      "Access",
                      "Correction",
                      "Export",
                      "Deletion",
                      "Objection",
                      "Other",
                    ].map((t) => (
                      <option key={t}>{t}</option>
                    ))}
                  </select>
                </label>
                <button className="primary">Start a privacy request</button>
                {m.requests.map((r: any) => (
                  <p key={r.id}>
                    {r.kind} · {r.status} · {r.id} {r.note}
                  </p>
                ))}
                <p>For help, contact {info.support}.</p>
              </form>
            </div>
          ) : page === "Administration" && m.role === "administrator" ? (
            <Admin refresh={refresh} />
          ) : page === "Advanced" && m.role === "analyst" ? (
            <Advanced />
          ) : (
            <Forecast
              analyst={m.role === "analyst"}
              performance={page === "Performance"}
              go={go}
              support={info.support}
            />
          )}
          {links}
        </main>
      </div>
      {pop}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
