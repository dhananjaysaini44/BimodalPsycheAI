FROM maven:4.0.0-rc-7-amazoncorretto-27 AS build
WORKDIR /workspace
COPY . .
RUN mvn -B -DskipTests package
FROM eclipse-temurin:27-jre-ubi10-minimal
WORKDIR /app
COPY --from=build /workspace/target/backend-*.jar /app/backend.jar
EXPOSE 8080
ENTRYPOINT ["java", "-jar", "/app/backend.jar"]