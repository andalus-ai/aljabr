plugins {
    java
}

dependencies {
    implementation(project(":plugins:ml:aljabr-tensor"))
    implementation(project(":backend:cpu:aljabr-backend-cpu"))
    implementation(project(":backend:cuda:aljabr-kernel-cuda"))
    implementation("org.jboss.logging:jboss-logging:3.6.1.Final")
    testImplementation(testFixtures(project(":backend:testing:aljabr-backend-testkit")))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
}

//
}
