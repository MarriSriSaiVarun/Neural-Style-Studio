import { Sun, Moon } from 'lucide-react';
import useThemeStore from '../store/useThemeStore';
import Logo from './Logo';

export default function Header() {
  const { theme, toggleTheme } = useThemeStore();

  return (
    <header className="sticky top-0 z-50 h-14 backdrop-blur-xl border-b border- [var(--border)]" style={{ backgroundColor: 'var(--bg-card)' }}>
      <div className="max-w-6xl mx-auto px-6 h-full flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <Logo size={28} />
          <span className="text-base font-medium tracking-tight text- [var(--text)]">
            Neural Style Studio
          </span>
        </div>
        <button
          onClick={toggleTheme}
          className="w-8 h-8 rounded-lg flex items-center justify-center text- [var(--text-secondary)] hover:text- [var(--text)] transition-colors duration-200 cursor-pointer"
          aria-label="Toggle theme"
        >
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
        </button>
      </div>
    </header>
  );
}
