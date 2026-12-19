import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import HeroSection from "@/components/landing/HeroSection";
import HowItWorksSection from "@/components/landing/HowItWorksSection";
import MethodologySection from "@/components/landing/MethodologySection";
import PrivacySection from "@/components/landing/PrivacySection";
import { ZoomThrough } from "@/components/ui/zoom-through";

const zoomItems = [
  {
    src: "/resources/i hope you find this someday(4K_HD).webm",
    alt: "Cinematic nature background",
  },
  {
    src: "/resources/🌳(MP4).mp4",
    alt: "Forest trees",
  },
  {
    src: "/resources/🌹(MP4).mp4",
    alt: "Rose in bloom",
  },
  {
    src: "/resources/Flower tunnel drawing _ Spring tunnel art_ Spring tunnel drawing_ Nature film(MP4).mp4",
    alt: "Spring flower tunnel",
  },
  {
    src: "/resources/flowers 🌸(MP4).mp4",
    alt: "Blossoming flowers",
  },
  {
    src: "/resources/NATURE ✨(MP4).mp4",
    alt: "Nature scenery",
  },
  {
    src: "/resources/peace(MP4).mp4",
    alt: "Peaceful nature",
  },
  {
    src: "/resources/Piece_nature(MP4).mp4",
    alt: "Calm nature scene",
  },
  {
    src: "/resources/Tt_ Dasom _ Hareketli grafik_ Uzaylılar_ Arkaplan tasarımları(MP4).mp4",
    alt: "Motion nature artwork",
  },
  {
    src: "/resources/Video aesthetic cat gif _ Cute cats video aesthetic_ Muslim photos_ Nature photography quotes(MP4).mp4",
    alt: "Nature aesthetic",
  },
  {
    src: "/resources/wallpaper engine anime ocean wallpaper live(MP4).mp4",
    alt: "Ocean waves",
  },
  {
    src: "/resources/コア _vhs _コア _fyp _explore _foryou [Video] _ Crazy core aesthetic nature_ Crazy core places_ Nature film(MP4).mp4",
    alt: "Atmospheric nature film",
  },
];

export default function HomePage() {
  return (
    <main className="flex min-h-screen w-full flex-col">
      <Navbar />
      <div id="step-in-section" className="w-full bg-[#F2EDE7] text-[#2F2F2F]">
        <ZoomThrough items={zoomItems} headline="Step Inside." length={3}>
          <div className="flex h-full flex-col items-center justify-center bg-[linear-gradient(0deg,rgba(47,47,47,0.65),rgba(47,47,47,0.25))] p-[5vw] text-center text-[#F2EDE7]">
            <h3 className="font-serif italic text-[clamp(4rem,12vw,10rem)] leading-[0.9] tracking-[-0.03em] text-[#F2EDE7]">
              PsycheAI
            </h3>
          </div>
        </ZoomThrough>
      </div>
      <HeroSection />
      <HowItWorksSection />
      <MethodologySection />
      <PrivacySection />
      <Footer />
    </main>
  );
}
