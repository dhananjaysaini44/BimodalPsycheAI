import Component, { type ProjectData } from "@/components/ui/stacking-card";

const psycheCards: ProjectData[] = [
  {
    number: "01",
    title: "What is PsycheAI?",
    description:
      "PsycheAI is an AI-powered voice analysis platform designed to explore meaningful patterns in human speech. It combines speech processing and machine learning to transform spoken responses into structured insights.",
    linkText: "Explore PsycheAI",
    href: "#methodology",
    link: "/images/8800830b873e89ebe7da39589c06051d.jpg",
    color: "#F2EDE7",
  },
  {
    number: "02",
    title: "Beyond Spoken Words",
    description:
      "Human speech carries more than just words. PsycheAI explores acoustic and vocal patterns to identify meaningful characteristics within recorded speech.",
    linkText: "Discover Our Approach",
    href: "#methodology",
    link: "/images/a49fa842d796cbb40fabd55d93d0e9b3.jpg",
    color: "#F2EDE7",
  },
  {
    number: "03",
    title: "The Science Behind Every Voice",
    description:
      "Using advanced speech processing techniques, including MFCC and eGeMAPS feature extraction, PsycheAI transforms voice recordings into structured acoustic representations for machine learning analysis.",
    linkText: "Explore Our Technology",
    href: "#methodology",
    link: "/images/b1decd7e733eded0c2c8634fa9efe6d6.jpg",
    color: "#F2EDE7",
  },
  {
    number: "04",
    title: "Designed Around Your Voice",
    description:
      "PsycheAI follows a participant-focused assessment approach. Open-ended prompts encourage natural responses while voice recordings capture the participant's speech for analysis.",
    linkText: "How It Works",
    href: "/assessment/new-session",
    link: "/images/b4194243ae0a2d86fb463a3d4efcefca.jpg",
    color: "#F2EDE7",
  },
  {
    number: "05",
    title: "Privacy by Design",
    description:
      "Participant privacy is central to PsycheAI. Audio data is handled through a secure processing pipeline, with controlled access and encrypted storage designed to protect sensitive recordings.",
    linkText: "Our Privacy Approach",
    href: "/privacy",
    link: "/images/b90f3a8f6a5ac052d6fbf81c97f99b0c.jpg",
    color: "#F2EDE7",
  },
];

export function HowItWorksSection() {
  return (
    <Component
      projects={psycheCards}
      heading="Understanding the mind, one voice at a time."
    />
  );
}

export default HowItWorksSection;
