import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  // Toggled by the `dark` class on <html> (see ThemeToggle), defaulting to the OS setting.
  darkMode: "class",
  theme: {
    extend: {},
  },
  plugins: [],
};

export default config;
