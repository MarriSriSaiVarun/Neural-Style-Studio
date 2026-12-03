export function formatFileSize(bytes) {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
}

export function formatScientific(value) {
  if (value === 0) return '0';
  const exp = Math.floor(Math.log10(Math.abs(value)));
  const mantissa = value / Math.pow(10, exp);
  if (exp === 0) return value.toFixed(1);
  return `${mantissa.toFixed(1)}e${exp}`;
}

export function logScale(position, min, max) {
  const minLog = Math.log10(min);
  const maxLog = Math.log10(max);
  return Math.pow(10, minLog + (position / 100) * (maxLog - minLog));
}

export function logScaleInverse(value, min, max) {
  const minLog = Math.log10(min);
  const maxLog = Math.log10(max);
  return ((Math.log10(value) - minLog) / (maxLog - minLog)) * 100;
}
