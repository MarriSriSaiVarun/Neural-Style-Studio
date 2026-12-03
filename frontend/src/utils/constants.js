export const PRESET_STYLES = [
  { id: 'starry_night', name: 'Starry Night', artist: 'Vincent van Gogh', era: 'Post-Impressionism', thumbnail: '/styles/starry_night.jpg' },
  { id: 'guernica', name: 'Guernica', artist: 'Pablo Picasso', era: 'Cubism', thumbnail: '/styles/guernica.jpg' },
  { id: 'water_lilies', name: 'Water Lilies', artist: 'Claude Monet', era: 'Impressionism', thumbnail: '/styles/water_lilies.jpg' },
  { id: 'ghibli', name: 'Studio Ghibli', artist: 'Studio Ghibli', era: 'Contemporary Anime', thumbnail: '/styles/ghibli.jpg' },
  { id: 'ukiyo_e', name: 'The Great Wave', artist: 'Katsushika Hokusai', era: 'Edo Period', thumbnail: '/styles/ukiyo_e.jpg' },
  { id: 'pop_art', name: 'Pop Art', artist: 'Andy Warhol Style', era: 'Pop Art', thumbnail: '/styles/pop_art.jpg' },
  { id: 'watercolor', name: 'Watercolor', artist: 'Classic Medium', era: 'Traditional', thumbnail: '/styles/watercolor.jpg' },
  { id: 'kandinsky', name: 'Composition VIII', artist: 'Wassily Kandinsky', era: 'Abstract', thumbnail: '/styles/kandinsky.jpg' },
  { id: 'da_vinci', name: 'Mona Lisa', artist: 'Leonardo da Vinci', era: 'Renaissance', thumbnail: '/styles/da_vinci.jpg' },
  { id: 'the_scream', name: 'The Scream', artist: 'Edvard Munch', era: 'Expressionism', thumbnail: '/styles/the_scream.jpg' },
];

export const DEFAULT_PARAMS = {
  contentWeight: 1,
  styleWeight: 1000000,
  resolution: 256,
  iterations: 150,
  colorPreservation: false,
  tvWeight: 0.001,
  method: 'gatys',        // 'gatys' (quality) or 'adain' (fast)
  styleStrength: 1.0,     // AdaIN alpha (0-1)
};

export const RESOLUTIONS = [
  { value: 256, label: '256px', badge: 'Fast' },
  { value: 512, label: '512px', badge: 'Balanced' },
  { value: 768, label: '768px', badge: 'HD' },
  { value: 1024, label: '1024px', badge: 'Ultra' },
];
