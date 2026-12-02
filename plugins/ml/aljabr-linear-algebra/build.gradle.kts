plugins {
    `java-library`
}

dependencies {
    // Tolerance is part of the public decomposition API. Export Numerics so
    // consumers of the linear-algebra artifact can compile against those
    // public signatures without declaring an otherwise hidden dependency.
    api(project(":plugins:ml:aljabr-numerics"))
    testImplementation("org.junit.jupiter:junit-jupiter")
}

tasks.test { useJUnitPlatform() }
