import { useState } from "react";
import { Segmented } from "@/components/Segmented";
import { Row, Section } from "./controls";

type Theme = "system" | "light" | "dark";

/** `index.html` applies the stored value before the first paint. */
function applyTheme(theme: Theme) {
  if (theme === "system") {
    localStorage.removeItem("theme");
    delete document.documentElement.dataset.theme;
  } else {
    localStorage.setItem("theme", theme);
    document.documentElement.dataset.theme = theme;
  }
}

export function Appearance() {
  const [theme, setTheme] = useState<Theme>(
    () => (localStorage.getItem("theme") as Theme | null) ?? "system",
  );
  return (
    <Section title="Appearance">
      <Row label="Theme">
        <Segmented
          label="Theme"
          value={theme}
          options={[
            { value: "system", label: "System" },
            { value: "light", label: "Light" },
            { value: "dark", label: "Dark" },
          ]}
          onChange={(next) => {
            applyTheme(next);
            setTheme(next);
          }}
        />
      </Row>
    </Section>
  );
}
