// Top-level build file: fixes the versions of the build tools.

// AGP (below) has Kotlin support built in, but it comes with Kotlin 2.2.10. LiteRT 2.4.2
// was compiled with Kotlin 2.4, which 2.2.10 can't read ("incompatible version of Kotlin").
// This block makes AGP use a newer Kotlin. Older tutorials add a separate
// "org.jetbrains.kotlin.android" plugin instead: don't, AGP 9 rejects it.
buildscript {
    repositories {
        google()
        mavenCentral()
    }
    dependencies {
        classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:2.4.21")
    }
}

// The Android Gradle Plugin (AGP) teaches Gradle how to build Android apps.
plugins {
    id("com.android.application") version "9.5.3" apply false
}
