import React, { Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  Landing,
  Shell,
  Dashboard,
  Studies,
  StudyDetails,
  NewAnalysis,
  System,
} from "./pages";
import { State } from "./ui";
import DemoAccess from "./demo-access";
import "./style.css";
const Viewer = lazy(() => import("./viewer"));
const Research = lazy(() => import("./research"));
const client = new QueryClient({
  defaultOptions: { queries: { staleTime: 15000, refetchOnWindowFocus: true } },
});
class Boundary extends React.Component<
  { children: React.ReactNode },
  { error: string | null }
> {
  state = { error: null as string | null };
  static getDerivedStateFromError(error: Error) {
    return { error: error.message };
  }
  render() {
    return this.state.error ? (
      <State title="This view could not be displayed">
        <p>{this.state.error}</p>
        <button onClick={() => location.reload()}>Reload application</button>
      </State>
    ) : (
      this.props.children
    );
  }
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Boundary>
      <QueryClientProvider client={client}>
        <DemoAccess>
          <BrowserRouter>
            <Suspense fallback={<State title="Loading workspace…" />}>
              <Routes>
                <Route path="/" element={<Landing />} />
                <Route path="/workspace" element={<Shell />}>
                  <Route index element={<Dashboard />} />
                  <Route path="new" element={<NewAnalysis />} />
                  <Route path="studies" element={<Studies />} />
                  <Route path="studies/:id" element={<StudyDetails />} />
                  <Route path="viewer/:id" element={<Viewer />} />
                  <Route path="compare/:id" element={<Viewer compare />} />
                  <Route path="research" element={<Research />} />
                  <Route
                    path="experiments"
                    element={<Research experiments />}
                  />
                  <Route path="system" element={<System />} />
                </Route>
                <Route
                  path="*"
                  element={
                    <State title="Page not found">
                      <a href="/">Return home</a>
                    </State>
                  }
                />
              </Routes>
            </Suspense>
          </BrowserRouter>
        </DemoAccess>
      </QueryClientProvider>
    </Boundary>
  </React.StrictMode>,
);

import "./enhancements.css";
import "./polish.css";
