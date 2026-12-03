export default function Logo({ size = 32 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 48 48"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
    >
      {/* Outer frame — brush stroke feel */}
      <rect
        x="4" y="4" width="40" height="40" rx="12"
        fill="url(#logo-gradient)"
        opacity="0.15"
      />
      <rect
        x="4" y="4" width="40" height="40" rx="12"
        stroke="url(#logo-gradient)"
        strokeWidth="1.5"
        fill="none"
        opacity="0.4"
      />

      {/* Neural network nodes */}
      {/* Left column */}
      <circle cx="15" cy="16" r="2.5" fill="url(#logo-gradient)" />
      <circle cx="15" cy="24" r="2.5" fill="url(#logo-gradient)" />
      <circle cx="15" cy="32" r="2.5" fill="url(#logo-gradient)" />

      {/* Right column */}
      <circle cx="33" cy="18" r="2.5" fill="url(#logo-gradient)" />
      <circle cx="33" cy="30" r="2.5" fill="url(#logo-gradient)" />

      {/* Connections */}
      <line x1="17" y1="16" x2="31" y2="18" stroke="url(#logo-gradient)" strokeWidth="1" opacity="0.5" />
      <line x1="17" y1="16" x2="31" y2="30" stroke="url(#logo-gradient)" strokeWidth="1" opacity="0.3" />
      <line x1="17" y1="24" x2="31" y2="18" stroke="url(#logo-gradient)" strokeWidth="1" opacity="0.3" />
      <line x1="17" y1="24" x2="31" y2="30" stroke="url(#logo-gradient)" strokeWidth="1" opacity="0.5" />
      <line x1="17" y1="32" x2="31" y2="18" stroke="url(#logo-gradient)" strokeWidth="1" opacity="0.2" />
      <line x1="17" y1="32" x2="31" y2="30" stroke="url(#logo-gradient)" strokeWidth="1" opacity="0.5" />

      {/* Center accent — style brush stroke */}
      <path
        d="M22 20 Q24 14 26 20 Q28 26 24 28 Q20 26 22 20Z"
        fill="url(#logo-gradient)"
        opacity="0.6"
      />

      <defs>
        <linearGradient id="logo-gradient" x1="4" y1="4" x2="44" y2="44">
          <stop offset="0%" stopColor="var(--accent)" />
          <stop offset="100%" stopColor="#8b5cf6" />
        </linearGradient>
      </defs>
    </svg>
  );
}
