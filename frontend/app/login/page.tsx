"use client";

import React from "react";
import { SignInPage } from "@/components/ui/sign-in";

export default function LoginPage() {
  const handleSignIn = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const formData = new FormData(event.currentTarget);
    console.log("Sign In submitted:", Object.fromEntries(formData.entries()));
  };

  return (
    <SignInPage
      videoSrc="/videos/blue-fluid.mp4"
      posterSrc="https://images.unsplash.com/photo-1550684848-fac1c5b4e853?auto=format&fit=crop&w=2000&q=80"
      onSignIn={handleSignIn}
      onGoogleSignIn={() => console.log("Google sign-in clicked")}
      onForgotPassword={() => console.log("Forgot password clicked")}
      onSignUp={() => console.log("Sign up clicked")}
    />
  );
}
