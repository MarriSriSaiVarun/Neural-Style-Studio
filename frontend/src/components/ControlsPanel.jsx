import { Zap, Settings } from 'lucide-react';
import useTransferStore from '../store/useTransferStore';
import { formatScientific, logScale, logScaleInverse } from '../utils/formatters';
import { RESOLUTIONS } from '../utils/constants';

function Slider({ label, value, min, max, step, displayValue, description, onChange }) {
  const fill = ((value - min) / (max - min)) * 100;

  return (
    <div>
      <div className="flex items-center justify-between mb-2">
        <label className="text-sm font-medium text- [var(--text)]">{label}</label>
        <span className="text-xs font-mono px-2 py-0.5 rounded bg- [var(--accent)]/10 text- [var(--accent)]">
          {displayValue ?? value}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full filled-track"
        style={{ '--fill': `${fill}%` }}
      />
      {description && (
        <p className="text-xs text- [var(--text-muted)] mt-1.5">{description}</p>
      )}
    </div>
  );
}

function Resolution({ value, onChange }) {
  return (
    <div>
      <label className="text-sm font-medium text- [var(--text)] block mb-2">Resolution</label>
      <div className="flex gap-2">
        {RESOLUTIONS.map((res) => (
          <button
            key={res.value}
            onClick={() => onChange(res.value)}
            className={`flex-1 py-2 px-3 rounded-lg text-sm font-medium cursor-pointer transition-colors duration-200 ${
              value === res.value
                ? 'bg- [var(--accent)] text-white'
                : 'bg- [var(--border)] text- [var(--text-secondary)] hover:text- [var(--text)]'
            }`}
          >
            <div className="text-center">
              <div>{res.label}</div>
              <div className={`text-[10px] mt-0.5 ${value === res.value ? 'text-white/70' : 'text- [var(--text-muted)]'}`}>
                {res.badge}
              </div>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}

function Toggle({ label, checked, onChange, description }) {
  return (
    <div>
      <div className="flex items-center justify-between mb-2">
        <label className="text-sm font-medium text- [var(--text)]">{label}</label>
        <button
          onClick={() => onChange(!checked)}
          className={`relative w-10 h-5 rounded-full transition-colors duration-200 cursor-pointer ${
            checked ? 'bg- [var(--accent)]' : 'bg- [var(--border)]'
          }`}
          role="switch"
          aria-checked={checked}
        >
          <div
            className="absolute top-0.5 w-4 h-4 rounded-full bg-white shadow-sm transition-transform duration-200"
            style={{ transform: checked ? 'translateX(22px)' : 'translateX(2px)' }}
          />
        </button>
      </div>
      {description && (
        <p className="text-xs text- [var(--text-muted)]">{description}</p>
      )}
    </div>
  );
}

function MethodSelector({ value, onChange }) {
  const methods = [
    {
      id: 'gatys',
      label: 'Quality',
      icon: Settings,
      desc: 'Optimization-based (slower, higher quality)',
    },
    {
      id: 'adain',
      label: 'Fast',
      icon: Zap,
      desc: 'Neural network (instant, requires trained model)',
    },
  ];

  return (
    <div className="col-span-full">
      <label className="text-sm font-medium text- [var(--text)] block mb-2">Transfer Method</label>
      <div className="grid grid-cols-2 gap-3">
        {methods.map((m) => {
          const Icon = m.icon;
          const selected = value === m.id;
          return (
            <button
              key={m.id}
              onClick={() => onChange(m.id)}
              className={`flex items-center gap-3 p-3 rounded-lg text-left cursor-pointer transition-all duration-200 ${
                selected
                  ? 'bg- [var(--accent)]/10 border border- [var(--accent)]/30 text- [var(--accent)]'
                  : 'bg- [var(--border)]/50 border border-transparent text- [var(--text-secondary)] hover:text- [var(--text)]'
              }`}
            >
              <Icon size={18} />
              <div>
                <div className="text-sm font-medium">{m.label}</div>
                <div className={`text-[10px] mt-0.5 ${selected ? 'text- [var(--accent)]/70' : 'text- [var(--text-muted)]'}`}>
                  {m.desc}
                </div>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

export default function ControlsPanel() {
  const { params, setParam } = useTransferStore();

  const isAdaIN = params.method === 'adain';
  const styleWeightPosition = logScaleInverse(params.styleWeight, 100, 10000000);

  return (
    <div className="glass-card">
      <h2 className="text-sm font-medium text- [var(--text)] mb-5">Parameters</h2>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <MethodSelector
          value={params.method}
          onChange={(v) => setParam('method', v)}
        />

        {isAdaIN ? (
          <>
            <Slider
              label="Style Strength"
              value={params.styleStrength}
              min={0.1}
              max={1.0}
              step={0.05}
              displayValue={`${Math.round(params.styleStrength * 100)}%`}
              description="How strongly to apply the style (100% = full style)"
              onChange={(v) => setParam('styleStrength', v)}
            />

            <Resolution
              value={params.resolution}
              onChange={(v) => setParam('resolution', v)}
            />

            <Toggle
              label="Preserve Original Colors"
              checked={params.colorPreservation}
              onChange={(v) => setParam('colorPreservation', v)}
              description="Keep the content image's color palette"
            />
          </>
        ) : (
          <>
            <Slider
              label="Content Weight"
              value={params.contentWeight}
              min={0.1}
              max={10}
              step={0.1}
              displayValue={params.contentWeight.toFixed(1)}
              description="Higher values preserve more of the original image structure"
              onChange={(v) => setParam('contentWeight', v)}
            />

            <Slider
              label="Style Weight"
              value={styleWeightPosition}
              min={0}
              max={100}
              step={1}
              displayValue={formatScientific(params.styleWeight)}
              description="Higher values apply style more aggressively"
              onChange={(pos) => setParam('styleWeight', Math.round(logScale(pos, 100, 10000000)))}
            />

            <Resolution
              value={params.resolution}
              onChange={(v) => setParam('resolution', v)}
            />

            <Slider
              label="Iterations"
              value={params.iterations}
              min={100}
              max={1000}
              step={50}
              description="More iterations = better quality but slower"
              onChange={(v) => setParam('iterations', v)}
            />

            <Slider
              label="Smoothness (TV Weight)"
              value={params.tvWeight * 10000}
              min={0}
              max={50}
              step={1}
              displayValue={(params.tvWeight * 10000).toFixed(0)}
              description="Reduces noise and artifacts in the output"
              onChange={(v) => setParam('tvWeight', v / 10000)}
            />

            <Toggle
              label="Preserve Original Colors"
              checked={params.colorPreservation}
              onChange={(v) => setParam('colorPreservation', v)}
              description="Keep the content image's color palette"
            />
          </>
        )}
      </div>
    </div>
  );
}
