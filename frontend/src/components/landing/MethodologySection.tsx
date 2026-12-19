import { ForestPassageHero } from "@/components/ui/forest-passage-hero";

const FONTS =
  "https://fonts.googleapis.com/css2?family=Albert+Sans:wght@400;500&family=Instrument+Serif&family=Manrope:wght@400;500&display=swap";

export function MethodologySection() {
  return (
    <div className="w-full" style={{ fontFamily: '"Manrope", ui-sans-serif, system-ui, sans-serif' }}>
      <link rel="stylesheet" href={FONTS} />
      <ForestPassageHero />
    </div>
  );
}

export default MethodologySection;
