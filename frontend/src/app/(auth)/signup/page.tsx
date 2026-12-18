"use client";

import Navbar from "@/components/layout/Navbar";
import { AuthFormSplitScreen } from "@/components/ui/login";

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export default function SignupPage() {
  const handleSignup = async () => {
    await sleep(1000);
  };

  return (
    <>
      <Navbar />
      <AuthFormSplitScreen
        logo={
          <span className="text-xl font-bold tracking-tight text-white">
            PsycheAI
          </span>
        }
        title="Create your account"
        description="Sign up to start using the PsycheAI research screening platform"
        imageSrc="https://cdn.21st.dev/assets/mirror/77/77284ad97d21e0dee793a11589164ab18f735a615b2cb38498848185ff58da92.jpg"
        imageAlt="Calm rolling hills landscape"
        onSubmit={handleSignup}
        forgotPasswordHref="/login"
        createAccountHref="/login"
      />
    </>
  );
}
